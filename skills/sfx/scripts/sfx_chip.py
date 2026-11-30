"""The 8-bit world: the NES and Game Boy sound chips as a small tracker. Every 8-bit preset made with it sounds as if
it came out of the same console: the same four kinds of channel, stepped once per video frame, mixed mono and dry.

    import sfx_chip as chip
    lead = [("C5", 4, {"dec": 1}), ("G4", 2), ("C5", 50, {"dec": 4, "vib": (25, 6.0, 9)})]
    x = chip.mix([("p50", lead, {"vol": 11}), ("tri", [("C3", 56)])])

Facts marked [S] are stated by a published source on the chips; [K] is remembered and not checked. For Bfxr's
generator (a different, freer machine) see sfx_bfxr.
"""
import math

import numpy as np
from scipy import signal

import sfx_dsp as d
from sfx_dsp import SR
from sfx_notes import hz

FRAME = SR // 60          # consoles update their sound registers once per video frame
_OS = 4                   # chip waves are drawn with hard edges at 4x the rate, then filtered down, so they do not alias
NES_CPU = 1789773.0       # [S] NTSC CPU clock; pulse f = CPU / (16 (t + 1)), triangle one octave lower
NES_NOISE = (4, 8, 16, 32, 64, 96, 128, 160, 202, 254, 380, 508, 762, 1016, 2034, 4068)   # [S] noise timer periods
_DUTY = {"p12": 0.125, "p25": 0.25, "p50": 0.5}
_CHAN_GAIN = {"p12": 1.0, "p25": 1.0, "p50": 1.0, "tri": 0.7, "noise": 0.65, "buzz": 0.65}   # [K] rough NES mixer balance


def _lfsr(short):
    """The NES noise shift register as a +-1 sequence: 32767 steps of hiss, or the short loop that buzzes."""
    tap, reg, out = (6 if short else 1), 1, []
    while True:
        reg = (reg >> 1) | (((reg ^ (reg >> tap)) & 1) << 14)
        out.append(1.0 if reg & 1 else -1.0)
        if reg == 1:
            return np.array(out)


_LFSR = {"noise": _lfsr(False), "buzz": _lfsr(True)}


def _chip_pitch(f, wave, machine):
    """Snap a frequency to what the chip's period register can make (this is why high chip notes are a little off)."""
    if machine == "gb":                                       # [S] pulse f = 131072 / (2048 - x), wave channel half that
        k = 131072.0 if wave != "tri" else 65536.0
        return k / (2048.0 - np.clip(np.round(2048.0 - k / f), 0, 2047))
    k = NES_CPU / (32.0 if wave == "tri" else 16.0)
    return k / (np.clip(np.round(k / f - 1.0), 8 if wave != "tri" else 2, 2047) + 1.0)


def track(wave, events, machine="nes", **base):
    """One chip channel, at _OS times the sample rate.

    wave    p12, p25, p50 (pulse widths), tri (the 4-bit staircase triangle), noise, buzz (noise in its short loop)
    events  (note, frames) or (note, frames, {options}); note is a name, Hz, None for a rest; for noise it is an
            index into NES_NOISE (0 = highest). Options (also settable for the whole track by keyword):
            vol 0-15, dec = frames per one-step volume drop (0 holds), gate = frames that sound,
            arp = semitone offsets cycled one per frame (how a chip plays a chord), vib = (cents, Hz, delay frames),
            slide = semitones per frame.
    machine "nes" or "gb" (the Game Boy's period register, for its pitches)
    Pitch and volume change only on frame edges, as on the hardware.
    """
    F, V = [], []
    for ev in events:
        note, frames = ev[0], int(ev[1])
        o = {**base, **(ev[2] if len(ev) > 2 else {})}
        if note is None:
            F += [F[-1] if F else 440.0] * frames
            V += [0] * frames
            continue
        vol, dec, gate = o.get("vol", 12), o.get("dec", 0), o.get("gate", frames)
        arp, vib, slide = o.get("arp", (0,)), o.get("vib"), o.get("slide", 0.0)
        f0 = NES_CPU / NES_NOISE[note] if wave in _LFSR else hz(note)
        for i in range(frames):
            semi = arp[i % len(arp)] + slide * i
            if vib and i >= vib[2]:
                semi += vib[0] / 100.0 * math.sin(2 * math.pi * vib[1] * (i - vib[2]) / 60.0)
            F.append(f0 * 2.0 ** (semi / 12.0))
            V.append(0 if i >= gate else max(0, vol - (i // dec if dec else 0)))
    F, V = np.array(F), np.array(V, dtype=float)
    if wave not in _LFSR:
        F = _chip_pitch(F, wave, machine)
    reps = FRAME * _OS
    ph = np.cumsum(np.repeat(F, reps)) / (SR * _OS)
    v = np.repeat(V, reps) / 15.0
    if wave in _DUTY:
        y = (np.where(ph % 1.0 < _DUTY[wave], 1.0, 0.0) - _DUTY[wave]) * 2.0 * v     # zero-mean, so volume steps do not thump
    elif wave == "tri":
        s = np.floor((ph % 1.0) * 32.0).astype(int)                                   # [S] 32 steps of 4-bit values
        y = (np.where(s < 16, 15 - s, s - 16) / 7.5 - 1.0) * (v > 0)                  # the triangle has no volume control
    else:
        seq = _LFSR[wave]
        y = seq[np.floor(ph).astype(np.int64) % len(seq)] * v
    return y * _CHAN_GAIN[wave]


def mix(tracks, machine="nes"):
    """Mix chip channels the way the console does: summed, mono, dry. tracks = [(wave, events, {track options}), ...]."""
    ys = [track(w, ev, machine, **(opts[0] if opts else {})) for w, ev, *opts in tracks]
    n = max(len(y) for y in ys)
    y = signal.resample_poly(sum(d.pad_to(y, n) for y in ys), 1, _OS)
    return d.lp(d.hp(y, 37.0, 1), 14000.0, 1) * 0.3          # [K] the console's output stage: a little bass cut, a soft top
