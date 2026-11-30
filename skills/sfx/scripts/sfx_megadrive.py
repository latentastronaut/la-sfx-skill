"""The 16-bit world, Mega Drive side: 4-operator FM as on the YM2612, its gritty 9-bit converter, and the plain square
of its second chip. Every Mega Drive-style preset made with it ends in `dac`, which is where the console's edge comes from.

    import sfx_megadrive as md
    from sfx_notes import play
    x = md.dac(play(md.brass, [(("E4", "G4", "C5"), 3), (("G4", "C5", "E5"), 12)], 0.09))

Facts marked [S] are stated by a published source on the console; [K] is remembered and not checked; [I] a guess.
No patch data was found for these instruments: the operator settings are invented.
"""
import math

import numpy as np

import sfx_dsp as d
from sfx_dsp import SR, secs
from sfx_notes import gate


def fm4(f, n, ops, alg="pairs", fb=0.0):
    """Four sine operators, as on the YM2612. ops = 4 x (ratio, level, attack s, decay tau s, sustain 0-1).

    A modulator's level is its index in radians; a carrier's is its volume. alg: "pairs" (1>2 + 3>4), "stack"
    (1>2>3>4) or "fan" (1 drives 2, 3 and 4). fb feeds operator 1 back into itself, which turns its sine towards a
    saw and then into noise. f may be an array (a pitch bend).
    """
    tt = np.arange(n) / SR
    ph = 2 * np.pi * np.cumsum(np.full(n, float(f)) if np.isscalar(f) else np.asarray(f, dtype=float)) / SR
    e = [lvl * (sus + (1.0 - sus) * np.exp(-tt / tau)) * np.minimum(1.0, tt / max(att, 1e-4)) for _, lvl, att, tau, sus in ops]
    p = [ph * o[0] for o in ops]
    if fb:
        o1, y1, y2 = np.empty(n), 0.0, 0.0
        for i, v in enumerate(p[0].tolist()):                 # the chip averages its last two outputs for the feedback
            y1, y2 = math.sin(v + fb * 0.5 * (y1 + y2)), y1
            o1[i] = y1
    else:
        o1 = np.sin(p[0])
    o1 = e[0] * o1
    if alg == "pairs":
        return e[1] * np.sin(p[1] + o1) + e[3] * np.sin(p[3] + e[2] * np.sin(p[2]))
    if alg == "stack":
        return e[3] * np.sin(p[3] + e[2] * np.sin(p[2] + e[1] * np.sin(p[1] + o1)))
    if alg == "fan":
        return sum(e[k] * np.sin(p[k] + o1) for k in (1, 2, 3))
    raise ValueError(f"unknown FM algorithm {alg!r} (pairs, stack, fan)")


def dac(x):
    """The Mega Drive's edge: a 9-bit converter [S] with a step at the zero crossing that grows audible as a note fades
    [S that it exists; K/I its size], then the console's dull output filter [K]."""
    y = x / (np.max(np.abs(x)) + 1e-12)
    y = np.round(y * 255.0) / 255.0
    y = np.where(y < 0, y - 3.0 / 255.0, y)
    return d.lp(y, 5500.0, 1)


BRASS_OPS = ((1.0, 3.5, 0.012, 0.06, 0.29), (1.0, 1.0, 0.008, 1.5, 0.8), (1.0, 2.5, 0.012, 0.08, 0.3), (1.005, 0.7, 0.008, 1.5, 0.8))


def brass(f, dur):
    """FM brass: the modulator index falls from 3.5 to 1.0 in about 150 ms, second pair slightly sharp."""
    y = fm4(f, secs(dur + 0.06), BRASS_OPS, fb=0.6)
    return gate(y, dur, 0.004, 0.06)


def bass(f, dur):
    """FM bass: a short serial stack, bright for 40 ms."""
    y = fm4(f, secs(dur + 0.05), ((1.0, 2.0, 0.001, 0.04, 0.2), (2.0, 1.5, 0.001, 0.05, 0.2),
                                  (1.0, 2.0, 0.001, 0.06, 0.3), (1.0, 1.0, 0.002, 0.4, 0.3)), alg="stack", fb=0.8)
    return gate(y, dur, 0.002, 0.05)


def psg(f, dur, steps=6, tau=0.07):
    """The Mega Drive's second chip: a plain square whose volume falls in 2 dB steps [K]."""
    n = secs(dur)
    att = np.minimum(15, np.floor(np.arange(n) / SR / tau * steps))
    return d.square(f, n) * 10.0 ** (-2.0 * att / 20.0) * (att < 15)
