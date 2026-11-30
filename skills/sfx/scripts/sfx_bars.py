"""Struck bars and bells for any world: partials with their own decays, and the noise of the strike that sets them off."""
import numpy as np

import sfx_dsp as d
from sfx_dsp import SR, secs

BAR = (1.0, 2.756, 5.404, 8.93)            # free-free bar modes, the glockenspiel family (published ratios)


def bar(f, ratios, amps, taus, n, attack=0.0005):
    """A struck bar or bell: sines at f * ratios, each with its own decay time constant (seconds)."""
    tt = np.arange(n) / SR
    y = sum(a * np.sin(2 * np.pi * f * r * tt) * np.exp(-tt / tau) for r, a, tau in zip(ratios, amps, taus) if f * r < SR * 0.45)
    return d.fade(y, attack, 0.0)


def strike(n, rng, lo, hi, seconds, gain_db):
    """The noise of a strike: a band of noise `seconds` long, in an array n long."""
    k = min(n, secs(seconds * 4))
    y = np.zeros(n)
    y[:k] = d.bp(d.noise(k, rng), lo, hi) * d.perc(k, 0.0003, seconds) * 3.0 * d.db(gain_db)
    return y
