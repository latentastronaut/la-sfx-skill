"""Blows, falls and arrows: a 2D-game punch, an 8-bit fall and bounce, and arrows (into wood, 8-bit and cartoon).

What each part follows:
  arrow into wood  van den Doel and Pai's modal bank (two-pole resonators struck by a raised-cosine contact force) for
                   the board, and a shaft clamped at the head and free at the tail, whose wobble shakes its upper
                   partials
  8-bit            the NES pulse, triangle and noise channels with their real period tables and noise shift register,
                   one value per video frame, drawn directly with sfx_dsp rather than with sfx_chip (whose oversampled
                   channels give different samples), so they still make the exact samples that were heard and kept
"""
import numpy as np
from scipy import signal

import sfx_dsp as d
from sfx_dsp import SR, secs
from sfx_presets import preset, sound

sound("punch_kick", "Punch, kick")
sound("body_fall", "Body fall")
sound("arrow", "Arrow")


def _n(x):
    """Peak at 1, so the gains in a layer list mean what they say."""
    return x / (np.max(np.abs(x)) + 1e-12)


def resonate(exc, freqs, t60s, amps):
    """A bank of two-pole resonators driven by any force signal: strike it with a pulse, or scrape it with noise."""
    y = np.zeros(len(exc))
    for f, t, a in zip(freqs, t60s, amps):
        if f < SR * 0.45:
            r, th = np.exp(-6.908 / (t * SR)), 2 * np.pi * f / SR
            y += signal.lfilter([0.0, a * r * np.sin(th)], [1.0, -2 * r * np.cos(th), r * r], exc)
    return y


def struck(n, contact, freqs, t60s, amps, at=0.0):
    """A soft or slow blow on a few low modes. A one-sided push also leaves a slow heave under the lowest mode, which is not sound: it is removed."""
    return d.hp(resonate(force_pulse(n, contact, at), freqs, t60s, amps), 0.8 * float(np.min(freqs)), 4)


def force_pulse(n, seconds, at=0.0):
    """Contact force of one impact, 1 - cos over the contact time: about 0.2 ms steel on steel, 10-50 ms a body."""
    k = max(3, secs(seconds))
    exc = np.zeros(n)
    w = 1.0 - np.cos(2 * np.pi * np.arange(k) / k)
    i = secs(at) if at > 0 else 0
    m = min(k, n - i)
    exc[i:i + m] = (w / w.sum())[:m]
    return exc


def shaped_burst(rng, n, bands, attack=0.002):
    """One noise split into octave bands, each with its own level (dB) and time to fall 20 dB (ms): a measured thud."""
    w = rng.standard_normal(n)
    t = np.arange(n) / SR
    out = np.zeros(n)
    for lo, hi, level, t20 in bands:
        b = d.bp(w, lo, hi, 2)
        out += b / (np.sqrt(np.mean(b * b)) + 1e-12) * d.db(level) * np.exp(-2.3026 * t / (t20 / 1000.0))
    a = min(n, secs(attack))
    out[:a] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(a) / a)
    return out


# NES sound channels. CPU clock 1789773 Hz; one value per video frame (1/60 s), which is why pitch and level move in steps.
_CPU = 1789773.0
_NES_NOISE = (4, 8, 16, 32, 64, 96, 128, 160, 202, 254, 380, 508, 762, 1016, 2034, 4068)
_LFSR = {}


def _frames(values):
    return np.repeat(np.asarray(values, dtype=float), SR // 60)


def _lfsr(short):
    if short not in _LFSR:
        reg, bits = 1, []
        while True:                                                   # run the shift register until it comes round again
            fb = (reg ^ (reg >> (6 if short else 1))) & 1
            reg = (reg >> 1) | (fb << 14)
            bits.append(1.0 - 2.0 * (reg & 1))
            if reg == 1:
                break
        _LFSR[short] = np.array(bits)
    return _LFSR[short]


def nes_noise(periods, volumes, short=False):
    """The noise channel: periods are indexes 0 (hiss) to 15 (rumble) into the chip's table, volumes 0-15, one per frame."""
    clock = _CPU / np.array(_NES_NOISE)[np.asarray(periods, dtype=int)]
    pos = np.floor(np.cumsum(_frames(clock)) / SR).astype(np.int64)
    bits = _lfsr(short)
    return bits[pos % len(bits)] * _frames(volumes) / 15.0


def nes_pulse(freqs, volumes, duty=0.5):
    """A pulse channel: duty 0.125, 0.25 or 0.5; pitch snapped to the chip's 11-bit timer."""
    timer = np.clip(np.round(_CPU / (16.0 * np.asarray(freqs, dtype=float)) - 1.0), 8, 2047)
    wave = d.square(_frames(_CPU / (16.0 * (timer + 1.0))), width=duty) - (2.0 * duty - 1.0)    # centred, or every volume step thumps
    return wave * _frames(volumes) / 15.0


def nes_triangle(freqs, gate=None):
    """The triangle channel: a 16-step staircase triangle with no volume control, only on and off."""
    timer = np.clip(np.round(_CPU / (32.0 * np.asarray(freqs, dtype=float)) - 1.0), 2, 2047)
    tri = np.round((d.triangle(_frames(_CPU / (32.0 * (timer + 1.0)))) + 1.0) * 7.5) / 7.5 - 1.0
    return tri if gate is None else tri * _frames(gate)


def _chip_out(x):
    """Chip sounds leave as they are: no fade, no room, only the level."""
    return d.finish(x, fade_in=0.0, fade_out=0.002, tail_db=None)


# ================================================================ punch_kick
@preset("punch_kick", "Arcade punch, dry", "arcade", "feedback", level=-19.0, heard="kept", use="A punch lands on an enemy in a 2D game")
def punch_kick_arcade_crunch(rng):
    """Shaped like a game hit (Bfxr's Hit/Hurt presses, an 8-bit hurt or crunch): all of it starts on the first sample,
    sits in the middle and is gone in 0.13 s, each layer falling nearly straight down as a chip's envelope does. A crunch
    of noise at 900-3500 Hz crushed to 5 bits leads for 80 ms, a square wave plunges from 1000 to 220 Hz under it (the
    falling 'pow' of the chip hits), and a 100 ms puff of noise under 450 Hz gives some weight without a pitch-dropping
    thud. Dry, centred."""
    c, p, b = secs(0.08), secs(0.13), secs(0.1)
    fall = lambda k: d.fade(d.line(k, 1.0, 0.0, 1.2), 0.0005)        # noqa: E731  (a chip's envelope: nearly straight down, no long tail)
    crunch = np.clip(d.bp(d.noise(c, rng), 900.0, 3500.0) * 6.0, -1.0, 1.0) * fall(c)
    crunch = np.round(crunch * 16.0) / 16.0                           # 5-bit grit, as an 8-bit crunch has
    pow_ = d.lp(d.square(d.glide(p, 1000.0, 220.0, 0.6), width=0.35), 4000.0, 2) * fall(p)
    body = d.lp(d.noise(b, rng, "pink"), 450.0, 2) * fall(b)
    x = d.layer([(_n(crunch), 0, 0), (_n(pow_), 0, -4), (_n(body), 0, -6)])
    return d.finish(d.mono(x), fade_out=0.01)


# ================================================================ body_fall
@preset("body_fall", "8-bit fall and bounce", "8-bit", "feedback", level=-22.0, heard="kept", use="A character falls and bounces in an 8-bit game")
def body_fall_8bit(rng):
    """On NES channels: the triangle falls 98 to 41 Hz over 6 frames with a low rumble of the noise channel (period
    indexes 12 to 15), then the same again 100 ms later, shorter: the bounce. Two thuds 100 ms apart read as 'fell and
    bounced' in a platformer. Very low: at 41 Hz the triangle is nearly silent on small speakers."""
    tri = nes_triangle([98, 82, 65, 55, 46, 41, 87, 65, 49, 41, 41, 41], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0])
    nz = nes_noise([12, 13, 14, 15, 15, 15, 13, 14, 15, 15, 15, 15], [14, 11, 8, 5, 3, 0, 9, 6, 4, 2, 1, 0])
    return _chip_out(tri * 0.8 + nz * 0.7)


# ================================================================ arrow
def _thunk(rng, n, free=0.5, wobble_t60=0.6):
    """An arrow stopping in wood: click, thump, the board's knock, then the shaft shaking, clamped at the head and free at the tail."""
    t = np.arange(n) / SR
    f1 = 3.516 * 1.92 / free ** 2                                      # clamped-free first mode from the shaft's measured stiffness
    click = d.hp(rng.standard_normal(n), 2500.0, 2) * d.decay(n, 0.004)
    thump = d.sine(70.0 + 50.0 * np.exp(-t / 0.02)) * d.perc(n, 0.001, 0.09)
    board = struck(n, 0.0012, [185.0, 300.0, 470.0, 760.0, 1180.0], [0.13, 0.1, 0.07, 0.05, 0.03], [1.0, 0.8, 0.5, 0.3, 0.15])
    knock = shaped_burst(rng, n, [(250, 500, -10, 29), (500, 1000, -18, 18), (1000, 2000, -14, 9), (2000, 4000, -15, 8), (4000, 8000, -17, 9)], 0.0005)
    shake = np.sin(2 * np.pi * f1 * t)                                 # the visible wobble itself is below hearing; it rattles what is above it
    buzz = (d.sine(f1 * 6.27, n) + 0.45 * d.sine(f1 * 17.55, n) * np.exp(-t / 0.08)) * (0.55 + 0.45 * shake) * d.perc(n, 0.004, wobble_t60)
    rattle = d.bp(rng.standard_normal(n), 600.0, 2600.0, 1) * np.maximum(shake, 0.0) ** 6 * d.perc(n, 0.01, wobble_t60 * 0.8)
    return d.layer([(_n(board), 0, 0), (_n(thump), 0, -3), (_n(knock), 0, -6), (_n(click), 0, -9), (_n(buzz), 0, -6), (_n(rattle), 0, -13)]), f1


@preset("arrow", "Arrow into wood", "realistic", "foley", level=-19.0, heard="kept", use="An arrow thuds into a wooden target, door or tree")
def arrow_hit_wood(rng):
    """Click, a thump falling 120 to 70 Hz, a board's knock (modes 185 to 1180 Hz ringing about 0.1 s, band levels
    measured from the sfx-kit's heavy firm impact), then the shaft clamped at the head with 0.5 m free: its 27 Hz wobble
    is too low to hear, so what sounds is its second and third partials (169 and 474 Hz) shaken at that rate, and a
    rattle against the wood each cycle, gone in about 0.5 s: 'thock-drrrr'. The wobble partials come from a measured
    shaft stiffness and textbook ratios, not from a recording."""
    x, _ = _thunk(rng, secs(0.9))
    return d.finish(d.reverb(x, t60=0.35, mix=0.07, bright=0.4, seed=32), fade_out=0.08)


@preset("arrow", "8-bit shot and hit", "8-bit", "feedback", level=-23.0, heard="kept", use="Shooting an arrow that lands, in an 8-bit game")
def arrow_8bit(rng):
    """On NES channels: a pulse (duty 25%) sliding 900 to 200 Hz in 5 frames for the release, 12 frames of quiet mid
    noise for the flight (period indexes 10 to 7, so it rises a little in pitch and level as it comes), then a 110 Hz
    pulse blip with the noise falling into rumble for the hit. The flight keeps to the noise channel's middle settings,
    under 3 kHz: its brightest settings make a flat hiss near 12 kHz that does not read as an arrow. Three events in
    0.37 s; in a game the flight time would follow the distance. Hit mark at 17 frames, the sync point."""
    k = 22
    pf = [900, 640, 450, 300, 200] + [200] * 12 + [110] * 5
    pv = [12, 11, 9, 7, 4] + [0] * 12 + [15, 12, 8, 4, 2]
    nidx = [3] * 5 + [10, 10, 9, 9, 9, 9, 8, 8, 8, 8, 7, 7] + [9, 11, 13, 15, 15]
    nv = [0] * 5 + [2, 3, 4, 4, 4, 4, 4, 4, 5, 5, 6, 6] + [12, 6, 2, 0, 0]
    assert len(pf) == len(pv) == len(nidx) == len(nv) == k
    x = nes_pulse(pf, pv, 0.25) * 0.6 + nes_noise(nidx, nv) * 0.6
    return _chip_out(x), {"hit": 17 / 60.0, "release": 0.0}


@preset("arrow", "Cartoon thwip and boing", "cartoon", "accent", level=-20.0, heard="kept", use="A cartoon arrow sticks in a wall and wobbles")
def arrow_cartoon_boing(rng):
    """A whistle sweeping 1.5 to 4 kHz in 130 ms [I], a woody thunk, then the shaft's 'doioioing': a buzzy 300 Hz tone
    (seven harmonics) whose pitch swings 14% either way at 9 Hz slowing to 6 Hz and settling as it dies over 0.9 s,
    through a band that opens from 800 Hz to 2 kHz and back on every swing (the 'oi'), with only a light swell in level.
    The wobble moves the pitch and the tone colour, not the loudness: a wobble chopped in level sounds like a phone
    vibrating. Hit mark at 0.13 s."""
    k = secs(0.13)
    f = d.glide(k, 1500.0, 4000.0, 0.8)
    thwip = (d.sine(f) * 0.5 + d.sweep(rng.standard_normal(k), "bp", f, q=6.0)) * np.linspace(0.0, 1.0, k) ** 1.2
    n = secs(1.0)
    t = np.arange(n) / SR
    board = struck(n, 0.0012, [210.0, 340.0, 520.0], [0.12, 0.09, 0.06], [1.0, 0.7, 0.4])
    wob = np.sin(2 * np.pi * np.cumsum(d.line(n, 9.0, 6.0)) / SR)
    swing = np.exp(-t / 0.35)                                         # the swing settles faster than the tone dies
    fb = 300.0 * (1.0 + 0.14 * wob * swing)
    buzz = sum(d.sine(fb * h) / h for h in range(1, 8))
    oi = d.sweep(buzz, "bp", 1300.0 * 1.6 ** (wob * (0.3 + 0.7 * swing)), q=2.0)
    boing = (oi + 0.3 * d.sine(fb)) * (0.85 + 0.15 * wob) * d.perc(n, 0.01, 0.9)
    out = d.layer([(d.pan(_n(d.fade(thwip, 0, 0.003)), np.linspace(-0.7, 0.0, k)), 0, -8), (_n(board), 0.13, 0), (_n(boing), 0.14, -5)])
    return d.finish(out, fade_out=0.08), {"hit": 0.13, "start": 0.0}
