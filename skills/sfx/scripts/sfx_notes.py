"""Notes for the world toolkits: note names as Hz, and a line of notes played on an instrument function."""
import numpy as np

import sfx_dsp as d
from sfx_dsp import secs

_SEMI = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def hz(note):
    """'C5', 'Bb4', 'F#3' or a number of Hz, as Hz (A4 = 440).

    Not sfx_recipes.hz: the two differ in the last bits for about half of all notes, and the presets built on this one
    were kept as this one tunes them."""
    if not isinstance(note, str):
        return float(note)
    name, octave = note[:-1], int(note[-1])
    s = _SEMI[name[0]] + name.count("#") - name[1:].count("b")
    return 440.0 * 2.0 ** ((s - 9) / 12.0 + octave - 4)


def gate(y, dur, attack, release):
    """Raised-cosine attack, and a release that starts when the note is let go at `dur` seconds."""
    n, k = len(y), min(len(y), secs(dur))
    e = np.ones(n)
    e[k:] = 0.5 + 0.5 * np.cos(np.pi * np.arange(n - k) / max(1, n - k))
    return d.fade(y * e, attack, 0.0)


def play(inst, notes, unit=1.0, **kw):
    """A line for one sample-like instrument. notes = [(note | (chord, ...) | None, units[, gain dB]), ...]; returns mono.

    inst(f, dur, **kw) is any instrument function (sfx_snes.brass, sfx_megadrive.bass, ...). Each note's release rings
    over the next, as on a sampler. Durations are in `unit` seconds, so a slowing tempo is written as growing durations.
    """
    t, parts = 0.0, []
    for ev in notes:
        note, dur = ev[0], ev[1] * unit
        if note is not None:
            for one in (note if isinstance(note, tuple) else (note,)):
                parts.append((inst(hz(one), dur, **kw), t, ev[2] if len(ev) > 2 else 0.0))
        t += dur
    return d.pad_to(d.mono(d.layer(parts)), secs(t))
