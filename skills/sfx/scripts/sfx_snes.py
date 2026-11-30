"""The 16-bit world, Super Nintendo side: sample-like instrument tones, everything through the console's 32 kHz stage
and its echo (it has no reverb). Every SNES-style preset made with it shares that colour.

    import sfx_snes as snes
    from sfx_notes import play
    brass = play(snes.brass, [("G4", 1), ("C5", 3), (("G5", "E5", "C5"), 10)], 0.1)
    x = snes.mix([(brass, 0, 0), (snes.bell(1046.5), 0.6, -11)], steps=9)

Facts marked [S] are stated by a published source on the console; [I] is a guess.
"""
import numpy as np
from scipy import signal

import sfx_dsp as d
from sfx_dsp import SR, secs
from sfx_notes import gate


def colour(x):
    """The S-DSP's colour: everything passes through 32 kHz [S], and its interpolation dulls the top [S; amount I]."""
    y = signal.resample_poly(signal.resample_poly(x, 2, 3, axis=0), 3, 2, axis=0)[:len(x)]
    return d.lp(y, 7500.0, 1)


def echo(x, steps=8, feedback=0.4, mix=0.3, damp=4000.0):
    """The S-DSP echo: delay in 16 ms steps up to 15 (240 ms) [S], each repeat passing a low-pass in the feedback path."""
    D = secs(steps * 0.016)
    reps = min(12, int(np.ceil(np.log(0.003) / np.log(max(feedback, 1e-3)))) + 1)
    out, cur = d.pad_to(x.copy(), len(x) + D * reps), x
    for k in range(1, reps + 1):
        cur = d.lp(cur, damp, 1) * (1.0 if k == 1 else feedback)
        out[k * D:k * D + len(cur)] += cur * mix
    return out


def mix(parts, steps=8, feedback=0.4, mix=0.3):
    """Layer [(signal, start seconds, gain dB), ...] and put the mix through the 32 kHz stage and the echo."""
    return echo(colour(d.layer(parts)), steps, feedback, mix)


def brass(f, dur, bend=0.0):
    """Brass stab: two saws whose filter swells open and settles, with a small scoop up into the note. bend = semitones over the note."""
    n = secs(dur + 0.09)
    tt = np.arange(n) / SR
    fr = f * 2.0 ** ((-0.35 * np.exp(-tt / 0.02) + bend * tt / max(dur, 1e-3)) / 12.0)
    fr = fr * (1.0 + 0.004 * np.sin(2 * np.pi * 5.5 * tt) * np.clip((tt - 0.18) / 0.2, 0.0, 1.0))
    cut = 500.0 + 2300.0 * (1.0 - np.exp(-tt / 0.03)) - 700.0 * (1.0 - np.exp(-np.maximum(tt - 0.06, 0.0) / 0.15))
    y = d.sweep(d.saw(fr) + 0.6 * d.saw(fr * 1.004, phase=0.3), "lp", np.minimum(cut * (f / 260.0) ** 0.5, 6000.0), q=0.9)
    return gate(y, dur, 0.015, 0.09)


def strings(f, dur):
    """String pad: three detuned saws under a low-pass, a slow attack and a long release."""
    n = secs(dur + 0.25)
    tt = np.arange(n) / SR
    vib = 1.0 + 0.003 * np.sin(2 * np.pi * 5.0 * tt)
    y = sum(d.saw(f * vib * 2.0 ** (c / 1200.0), phase=p) for c, p in ((-8, 0.0), (0, 0.37), (7, 0.71)))
    return gate(d.lp(y, 2600.0, 2) / 3.0, dur, 0.07, 0.25)


def bell(f, dur=0.0, bright=1.0, damp=1.0):
    """Soft bell (glockenspiel-like): free-bar partials 1 : 2.756 : 5.404 [S ratios], higher ones dying faster [I]."""
    n = secs(1.6 * damp + 0.05)
    tt = np.arange(n) / SR
    y = sum(a * np.sin(2 * np.pi * f * r * tt) * np.exp(-tt / (tau * damp))
            for r, a, tau in ((1.0, 1.0, 0.30), (2.756, 0.32 * bright, 0.13), (5.404, 0.12 * bright, 0.05)) if f * r < 15000)
    return d.fade(y, 0.0015, 0.01)


def slap(f, dur):
    """Slap bass: an FM pluck that starts bright and closes in 35 ms, with a 3 ms pop on the front."""
    n = secs(min(dur, 0.5) + 0.08)
    tt = np.arange(n) / SR
    y = d.fm(f, 1.0, 5.0 * np.exp(-tt / 0.035) + 0.7, n) * np.exp(-tt / 0.22)
    k = secs(0.003)
    y[:k] += 0.35 * np.sin(2 * np.pi * 2200.0 * tt[:k]) * np.hanning(k)
    return gate(y, min(dur, 0.5), 0.001, 0.08)
