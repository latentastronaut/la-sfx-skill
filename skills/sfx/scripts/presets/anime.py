"""Anime style: a sparkle run, a sweat drop, a toy-hammer bonk, an appearance, a power-up growl, tension beds,
transformation chimes, lock-on beeps, psychic-flash pings and realisation stings. No voices.

Most of this vocabulary came from analogue synthesizers, tape and a few simple effects, so the helpers at the top are
those effects: a phaser, a tape echo, a harmonizer, a chorus, a sample-and-hold and a bit crusher. In the notes on how
each is made, [S] marks something a published source states, [M] a value measured from a reference recording, [K]
something remembered and not checked, and [I] a guess; most of the numbers here are guesses, since few sources give
any.
"""
import numpy as np
from scipy import signal

import sfx_dsp as d
from sfx_dsp import SR, secs
from sfx_presets import preset, sound

sound("anime_sparkle", "Sparkle (glitter run)")
sound("anime_sweat", "Sweat drop")
sound("anime_bonk", "Bonk (comic hit)")
sound("anime_vanish", "Appear (teleport in)")
sound("anime_charge", "Power-up charge")
sound("anime_tension", "Tension (heartbeat, whine)")
sound("anime_transform", "Transformation shimmer")
sound("anime_lockon", "Lock-on")
sound("anime_newtype", "Psychic flash ping")
sound("anime_realize", "Realisation sting")


# ---------------------------------------------------------------- helpers
def phaser(x, rate=0.3, depth=0.6, stages=6, lo=300.0, hi=3200.0, mix=0.5, spread=0.25, block=64):
    """Phase shifter: a chain of all-pass filters swept by a slow wave, mixed with the dry sound so notches move through it."""
    xs = d.stereo(x)
    n = len(xs)
    t = np.arange(n) / SR
    out = np.empty_like(xs)
    for c in range(2):
        lfo = np.sin(2 * np.pi * (rate * t + c * spread))            # the right ear lags, which makes the sweep wide
        k = np.tan(np.pi * np.sqrt(lo * hi) * (hi / lo) ** (0.5 * depth * lfo) / SR)
        a = (k - 1.0) / (k + 1.0)
        wet, zi = np.empty(n), np.zeros((stages, 1))
        for i in range(0, n, block):
            seg = xs[i:i + block, c]
            for s in range(stages):
                seg, zi[s] = signal.lfilter([a[i], 1.0], [1.0, a[i]], seg, zi=zi[s])
            wet[i:i + block] = seg
        out[:, c] = xs[:, c] * (1.0 - mix) + wet * mix
    return out


def tape_echo(x, time=0.16, feedback=0.5, mix=0.4, tone=2600.0, wow=0.004, repeats=None):
    """Tape echo: every repeat goes through the tape again, so each one is darker, thinner and a little squashed."""
    xs = d.stereo(x)
    dl = secs(time)
    k = repeats or int(np.ceil(np.log(0.003) / np.log(min(max(feedback, 0.05), 0.95))))
    n = len(xs) + dl * k
    dry = d.pad_to(xs, n)
    wet, cur = np.zeros_like(dry), dry
    for _ in range(k):
        cur = np.tanh(d.hp(d.lp(cur, tone, 1), 110.0, 1) * 1.4) / 1.4 * feedback
        cur = np.concatenate([np.zeros((dl, 2)), cur[:n - dl]])
        wet += cur
    if wow:                                                           # the tape never runs at a perfectly even speed
        wet = d.pad_to(d.warp(wet, 1.0 + wow * np.sin(2 * np.pi * 0.7 * np.arange(n) / SR)), n)[:n]
    return dry + wet * mix


def harmonizer(x, semitones, window=0.045):
    """Pitch shift that keeps the length: two crossfading taps on a moving delay, as the first studio harmonizers did."""
    r = 2.0 ** (semitones / 12.0)
    w = window * SR

    def one(ch):
        i = np.arange(len(ch), dtype=float)
        p = (i * (1.0 - r) / w) % 1.0
        out = np.zeros(len(ch))
        for off in (0.0, 0.5):
            q = (p + off) % 1.0
            out += (0.5 - 0.5 * np.cos(2 * np.pi * q)) * np.interp(i - q * w, i, ch, left=0.0)
        return out

    return d.per_channel(one, x)


def chorus(x, rng, voices=3, lo=0.012, hi=0.025, rate=0.4, mix=0.5):
    """Chorus: a few copies on slowly moving short delays, so one voice sounds like several slightly out of tune."""
    xs = d.stereo(x)
    n = len(xs)
    i = np.arange(n, dtype=float)
    wet = np.zeros_like(xs)
    for v in range(voices):
        ph = rng.uniform()
        for c in range(2):
            dl = (lo + (hi - lo) * (0.5 + 0.5 * np.sin(2 * np.pi * (rate * (1 + 0.13 * v) * i / SR + ph + 0.25 * c)))) * SR
            wet[:, c] += np.interp(i - dl, i, xs[:, c], left=0.0) / voices
    return xs * (1.0 - mix) + wet * mix


def sample_hold(n, rate, values):
    """A stepped control signal: each value is held for 1/rate seconds, then the next one jumps in."""
    return np.asarray(values, dtype=float)[np.minimum((np.arange(n) * rate / SR).astype(int), len(values) - 1)]


def crush(x, bits=8, hold=4):
    """Bit crusher: fewer levels and a lower sample rate, the grain of an early sampler or a worn library tape copy."""
    y = x[(np.arange(len(x)) // hold) * hold]
    q = 2.0 ** (bits - 1)
    return np.round(y * q) / q


def plate(x, t60=0.4, mix=0.15):
    """A plate: dense, bright, no gap before it starts."""
    return d.reverb(x, t60=t60, mix=mix, bright=0.9, pre_delay=0.0)


def fm_bell(f, n, ratio=3.5, index=2.0, index_t60=0.4, t60=0.7):
    """A two-operator FM bell: the brightness falls faster than the level, as on an FM keyboard."""
    return d.fm(f, ratio, index * d.decay(n, index_t60), n) * d.perc(n, 0.001, t60)


def _bend(n, f0, f1, t):
    """A pitch that glides for t seconds and then holds."""
    m = min(secs(t), n)
    return np.concatenate([d.glide(m, f0, f1), np.full(n - m, float(f1))])


def _bars(freq, ratios, t60s, amps, n):
    """Struck partials that all follow one pitch curve (modal() cannot bend)."""
    return sum(a * d.sine(freq * r) * d.decay(n, t) for r, t, a in zip(ratios, t60s, amps))


def _freeze(x, at, fade=0.03):
    """Cut to silence: the sound for a held frame. Everything after `at` is gone within `fade` seconds."""
    return d.fade(d.stereo(x)[:secs(at + fade)], 0.0, fade)


def _dash(rng, seconds, f0, f1, q=2.5, attack=0.015):
    """A band of noise sweeping f0 to f1 Hz, fading out over its whole length."""
    n = secs(seconds)
    env = d.fade(d.line(n, 1.0, 0.0), attack, 0.0)
    return d.sweep(d.noise(n, rng), "bp", d.glide(n, f0, f1), q=q) * env


def _fwip(rng):
    """The teleport 'fwip': a sine falling 2400 to 600 Hz in 150 ms, chopped by a near-square 30 Hz tremolo at 70% depth,
    low-passed at 5 kHz, over a short rising noise whoosh."""
    n = secs(0.17)
    t = np.arange(n) / SR
    am = 1.0 - 0.7 * (0.5 + 0.5 * np.tanh(4.0 * np.sin(2 * np.pi * 30.0 * t)))
    chirp = d.lp(d.sine(_bend(n, 2400.0, 600.0, 0.15)) * am, 5000.0)
    air = d.pad_to(_dash(rng, 0.12, 1500.0, 7000.0) * 2.5, n)
    return d.fade(chirp + 0.3 * air, 0.002, 0.02)


def _beat(n, f0, f1, t60, grit):
    """One heart sound: a falling low sine, driven so that small speakers get harmonics of it."""
    return d.saturate(d.sine(_bend(n, f0, f1, 0.06)) * d.perc(n, 0.006, t60) * grit, 1.0) * np.tanh(1.0) / np.tanh(grit)


def _buzz(f, release=0.004):
    """A cockpit buzzer: a narrow pulse (35%) on a pitch curve, with soft edges."""
    return d.square(f, width=0.35) * d.fade(np.ones(len(f)), 0.002, release)


def _wobble(n, points):
    """A smooth pitch path through (seconds, hertz) points."""
    t = np.arange(n) / SR
    f = np.interp(t, [p[0] for p in points], [p[1] for p in points])
    return f[0] + d.lp(f - f[0], 9.0, 2)


PENTA = [1568.0, 1760.0, 2093.0, 2349.3, 2637.0, 3136.0, 3520.0, 4186.0, 4698.6, 5274.0, 6272.0]   # C major pentatonic, G6 to G8


# ---------------------------------------------------------------- sparkle
@preset("anime_sparkle", "Rising sparkle run", "anime", "accent", level=-22.0, heard="kept", use="A cute moment or a highlight sparkles on screen")
def anime_sparkle_run(rng):
    """The anime run of tiny high pings: eleven notes up the C major pentatonic from G6 over two octaves, 45 to 80 ms
    apart with jitter, each a sine plus its octave, falling in level and scattered across the stereo field, through a
    90 ms tape echo and a long bright plate [I: every number]."""
    parts, at = [], 0.0
    for i, f in enumerate(PENTA):
        n = secs(0.3)
        ping = (d.sine(f, n) + 0.3 * d.sine(2 * f, n)) * d.perc(n, 0.001, 0.26)
        parts.append((d.pan(ping, rng.uniform(-0.6, 0.6)), at, float(d.to_db(np.interp(i, [0, len(PENTA) - 1], [0.9, 0.4])))))
        at += rng.uniform(0.045, 0.08)
    x = tape_echo(d.layer(parts), time=0.09, feedback=0.35, mix=0.3, tone=6000.0)
    return d.finish(plate(x, 1.2, 0.22))


# ---------------------------------------------------------------- sweat
@preset("anime_sweat", "Sweat drop drip", "anime", "accent", level=-23.0, heard="kept", use="An awkward pause or an embarrassed beat")
def anime_sweat_drip(rng):
    """A sine with a little second harmonic gliding up from 1500 to 2400 Hz in 40 ms and dying in about 90 ms, dry: a
    bubble rises in pitch, and that upward flick is what says 'drip' [I]. The sweat-drop sound differs from show to show
    and no source describes it."""
    n = secs(0.14)
    f = _bend(n, 1500.0, 2400.0, 0.04)
    return d.finish((d.sine(f) + 0.15 * d.sine(2 * f)) * d.perc(n, 0.002, 0.11))


# ---------------------------------------------------------------- bonk
@preset("anime_bonk", "Toy hammer 'pako'", "anime", "accent", level=-20.0, heard="kept", use="A light comic smack on the head")
def anime_bonk_pako(rng):
    """The squeaky toy hammer: a 15 ms band of noise at 2.5 kHz for the contact on a small hollow body at 880 Hz (partials
    1 : 2.3 : 4.1 that sag to 800 Hz in the first 20 ms and ring about 80 ms, a temple-block model an octave and a half
    up), then the hammer's bellows, a thin reed chirp that rises and falls between 1.5 and 2.3 kHz just after the tick,
    16 dB down [I]. The short hollow ring and the sag are what make the tick a knock rather than a blip."""
    n = secs(0.12)
    body = _bars(_bend(n, 880.0, 800.0, 0.02), (1.0, 2.3, 4.1), (0.08, 0.04, 0.02), (1.0, 0.45, 0.2), n) * d.perc(n, 0.0005, 9.0)
    tick = body + 0.7 * d.sweep(d.noise(n, rng), "bp", 2500.0, q=3.0) * d.perc(n, 0.0005, 0.02) * 3.0
    m = secs(0.085)
    f = 1500.0 + 800.0 * np.sin(np.pi * np.linspace(0.0, 1.0, m)) ** 0.7
    squeak = d.bp(d.square(f, width=0.3), 1200.0, 5000.0) * d.fade(np.ones(m), 0.008, 0.03)
    return d.finish(d.layer([(tick, 0.0, 0.0), (squeak, 0.018, -16.0)]))


# ---------------------------------------------------------------- vanish
@preset("anime_vanish", "Appear with climbing echoes", "anime", "accent", level=-21.0, heard="kept",
        use="A character teleports in or something pops into view")
def anime_vanish_appear_spiral(rng):
    """The teleport 'fwip' played backwards for an arrival, then a classic harmonizer trick: an echo loop with the pitch
    shifter inside it, so each of six repeats, 70 ms apart, is three semitones higher and darker than the last [I], spread
    wide. The mark is the arrival, where the reversed chirp ends."""
    head = d.reverse(_fwip(rng))
    at = len(head) / SR
    n = len(head) + secs(0.07 * 7)
    cur, wet = d.pad_to(head, n), np.zeros(n)
    for _ in range(6):
        cur = d.lp(harmonizer(cur, 3.0, 0.02), 7000.0, 1) * 0.6
        cur = np.concatenate([np.zeros(secs(0.07)), cur[:n - secs(0.07)]])
        wet += cur
    return d.finish(d.layer([(head, 0.0, 0.0), (d.widen(wet, rng, 0.5), 0.0, -3.0)])), {"appear": at}


# ---------------------------------------------------------------- charge
@preset("anime_charge", "Power-up growl, hard cut", "anime", "transition", level=-20.0, heard="kept",
        use="Powering up before a reveal, stopping dead on it")
def anime_charge_fm_growl(rng):
    """FM with an inharmonic ratio (1.41) on a carrier creeping 110 to 165 Hz, the index swept 1 to 8 over 3 s so it goes
    from a hum to a snarl, a 20 Hz wobble, widened and through a slow phaser, then cut to silence for the held frame [I].
    The mark is the cut."""
    at = 3.0
    n = secs(at + 0.03)
    t = np.arange(n) / SR
    x = d.fm(d.glide(n, 110.0, 165.0), 1.41, d.line(n, 1.0, 8.0, 1.5), n)
    x = d.lp(x, 7000.0) * (1.0 - 0.3 * (0.5 + 0.5 * np.sin(2 * np.pi * 20.0 * t))) * d.fade(d.line(n, 0.25, 1.0), 0.05, 0.0)
    x = phaser(d.widen(x, rng, 0.4), rate=0.4, depth=0.6, mix=0.4)
    return d.finish(_freeze(x, at), tail_db=None, fade_out=0.0), {"cut": at}


# ---------------------------------------------------------------- tension
@preset("anime_tension", "Heartbeat speeding up", "anime", "bed", level=-22.0, heard="kept", use="Dread building before a reveal, ending in a cut")
def anime_tension_dread(rng):
    """A heartbeat whose timing is fitted to a stethoscope recording of a resting heart, 66 a minute [M]: the second sound
    comes a third of a beat after the first at 0.3 of its level and is the broader of the two. Thirteen beats start 0.9 s
    apart and close up 3% each time, each a falling low sine driven so small speakers get its harmonics, with its
    160-700 Hz part lifted for a laptop. Under them a drone of low sines beating 3.5 Hz apart, fading in, 30 dB down so
    the beats carry the bed; then a cut."""
    period, at, hits = 0.9, 0.15, []
    for _ in range(13):
        hits.append((at, period))
        at += period
        period *= 0.97
    total = at + 0.1
    n = secs(total)
    x = np.zeros(n)
    k = secs(0.3)
    for a, p in hits:
        for off, g, f0, f1, t60 in ((0.0, 1.0, 95.0, 50.0, 0.12), (0.33 * p, 0.32, 105.0, 65.0, 0.2)):
            i = secs(a + off)
            seg = _beat(k, f0, f1, t60, 3.0) * g
            x[i:i + k] += seg[:n - i]
    x = x + 1.5 * d.bp(x, 160.0, 700.0)                              # the part of the thump a laptop can play
    drone = (d.sine(55.0, n) + d.sine(58.5, n) + 0.6 * d.sine(110.0, n) + 0.6 * d.sine(117.0, n) + 0.2 * d.sine(220.0, n) + 0.2 * d.sine(234.0, n)) * d.fade(np.ones(n), 1.5, 0.0)
    out = d.layer([(x, 0.0, 0.0), (d.widen(drone, rng, 0.3), 0.0, -30.0)])
    return d.finish(_freeze(out, total - 0.05), tail_db=None, fade_out=0.0)


@preset("anime_tension", "'Doki doki' heartbeat loop", "anime", "bed", level=-24.0, heard="kept", loops=True,
        use="Under a crush or a nervous moment, looped")
def anime_tension_doki_loop(rng):
    """The romance heartbeat: higher (110 Hz falling to 70) and shorter than the dread one, 120 a minute, the second sound
    0.2 s after the first at 0.4 of its level, each beat a few milliseconds early or late and a little softer or louder so
    it is not mechanical [I]. Sixteen beats, a seamless 8 s loop, no drone. The tempo will fight any music that is not
    near 120."""
    beats, period = 16, 0.5
    n = secs(beats * period)
    x = np.zeros(n)
    k = secs(0.18)
    for b in range(beats):
        a = b * period + 0.02 + rng.uniform(-0.006, 0.006)
        for off, g, f0, f1, t60 in ((0.0, 1.0, 110.0, 70.0, 0.08), (0.2, 0.4, 130.0, 90.0, 0.1)):
            i = secs(a + off)
            x[i:i + k] += _beat(k, f0, f1, t60, 2.5) * g * rng.uniform(0.9, 1.0)
    skin = d.bp(x, 180.0, 700.0) * 1.5                                # the part of the thump a laptop can play
    return d.finish(x + skin, tail_db=None, fade_in=0.0, fade_out=0.0, dc=False)


@preset("anime_tension", "Stare-down whine", "anime", "bed", level=-27.0, heard="kept", use="Under a frozen stand-off, cut off when it breaks")
def anime_tension_whine(rng):
    """The thin high tone held under a frozen stand-off, known from watching rather than from any document [K]: three sines
    near 3.9 and 7.8 kHz that beat slowly against each other, creeping up 1% over 8 s with a breath of hiss, widened,
    fading in, then cut dead at the mark [I]."""
    at = 8.0
    n = secs(at + 0.03)
    up = d.glide(n, 1.0, 1.01)
    x = d.sine(3900.0 * up) + 0.8 * d.sine(3927.0 * up) + 0.25 * d.sine(7810.0 * up)
    x = x + 0.12 * d.bp(d.noise(n, rng), 3000.0, 9000.0)
    x = d.widen(x * d.fade(d.line(n, 0.5, 1.0), 1.5, 0.0), rng, 0.5)
    return d.finish(_freeze(x, at, 0.015), tail_db=None, fade_out=0.0), {"cut": at}


# ---------------------------------------------------------------- transform
@preset("anime_transform", "Chime climb into chord", "anime", "jingle", level=-21.0, heard="kept", use="A glow-up or a before and after; sweet chimes")
def anime_transform_fm_arpeggio(rng):
    """Twelve FM bells (ratio 3.5, brightness falling in 400 ms) climbing C major from C5 at 100 ms steps over a band of
    noise rising at 6 to 10 kHz, a glitter of high pentatonic pings, then a C major chord an octave up at 1.5 s (the mark);
    chorus and a 1.6 s room [I]. It is in C major and will clash with music in another key: pitched stings like this were
    tuned to the music [S]."""
    at = 1.5
    notes = [523.25, 659.26, 783.99, 880.0, 1046.5, 1174.7, 1318.5, 1568.0, 1760.0, 2093.0, 2637.0, 3136.0]
    parts = [(d.pan(fm_bell(f, secs(0.8)), np.interp(i, [0, 11], [-0.5, 0.5])), 0.1 * i, -4.0) for i, f in enumerate(notes)]
    for f in (1046.5, 1318.5, 1568.0, 2093.0):
        parts.append((fm_bell(f, secs(2.0), index=2.5, index_t60=0.6, t60=1.8), at, -5.0))
    for _ in range(14):
        n = secs(0.25)
        f = PENTA[rng.integers(4, len(PENTA))]
        parts.append((d.pan(d.sine(f, n) * d.perc(n, 0.001, 0.22), rng.uniform(-0.8, 0.8)), rng.uniform(0.9, 2.1), -16.0))
    m = secs(at)
    swell = d.bp(d.noise(m, rng), 6000.0, 10000.0) * d.line(m, 0.0, 1.0, 2.0)
    parts.append((d.widen(d.fade(swell, 0.0, 0.01), rng, 0.6), 0.0, -12.0))
    x = chorus(d.layer(parts), rng, mix=0.35)
    return d.finish(d.reverb(x, t60=1.6, mix=0.25, bright=0.7)), {"chord": at}


@preset("anime_transform", "Lo-fi shimmer shower", "anime", "transition", level=-21.0, heard="kept", use="A magical transformation; grainy, retro glitter")
def anime_transform_shimmer_shower(rng):
    """The chain from a synth-forum thread on magical-girl transformation sounds [S for the chain, I for every number]:
    noise through a very resonant filter whose pitch jumps 24 times a second (sample and hold) over C major pentatonic notes
    that climb for 1.8 s, then distortion, a bit crusher and a tape echo, ending on an FM cymbal-like ring (the mark)."""
    at = 1.8
    n = secs(at)
    scale = np.array([1046.5, 1174.7, 1318.5, 1568.0, 1760.0, 2093.0, 2349.3, 2637.0, 3136.0, 3520.0, 4186.0, 4698.6, 5274.0])
    steps = int(at * 24) + 1
    vals = [scale[int(np.clip(round(np.interp(s, [0, steps - 1], [1, len(scale) - 3]) + rng.integers(-2, 3)), 0, len(scale) - 1))]
            for s in range(steps)]
    x = d.sweep(d.noise(n, rng), "bp", sample_hold(n, 24.0, vals), q=28.0) * 8.0
    x = crush(d.saturate(x * d.fade(d.line(n, 0.3, 1.0), 0.01, 0.02), 3.0), bits=9, hold=3)
    m = secs(1.0)
    ring = d.fm(5200.0, 1.41, 2.5 * d.decay(m, 0.5), m) * d.perc(m, 0.001, 0.9) + fm_bell(2093.0, m, t60=0.9)
    y = d.layer([(d.hp(d.lp(x, 9000.0), 600.0, 2), 0.0, -3.0), (ring, at, 0.0)])
    return d.finish(plate(tape_echo(y, time=0.12, feedback=0.4, mix=0.35, tone=4500.0), 0.8, 0.15)), {"ring": at}


# ---------------------------------------------------------------- lock-on
# Cockpit buzzers were given an old analogue character [S]: a narrow pulse, band-passed 700 Hz to 3.5 kHz and driven. A
# wider band leaves the beeps nearly pure tones, which sound like a microwave.
@preset("anime_lockon", "Four beeps, then lock", "anime", "signal", level=-22.0, heard="kept", use="A target locks on; quick and even")
def anime_lockon_beeps(rng):
    """Four buzzer beeps at 1800 Hz (50 ms on, 70 ms off), each drooping 3% in pitch, then a steady 220 ms lock tone a
    fourth up at 2400 Hz (the mark) [I], in a trace of a small room."""
    at = 4 * 0.12
    n = secs(0.05)
    parts = [(_buzz(d.glide(n, 1836.0, 1776.0)), 0.12 * i, 0.0) for i in range(4)] + [(_buzz(np.full(secs(0.22), 2400.0), 0.01), at, 0.0)]
    x = d.saturate(d.bp(d.mono(d.layer(parts)), 700.0, 3500.0), 2.0)
    return d.finish(d.reverb(x, t60=0.2, mix=0.12, bright=0.5, pre_delay=0.003)), {"lock": at}


@preset("anime_lockon", "Scan closing in, then lock", "anime", "signal", level=-22.0, heard="kept", use="A target is searched for, then found; longer build")
def anime_lockon_scan(rng):
    """Nine buzzer beeps at 1500 Hz whose gaps shrink from 220 to 60 ms as the target is found, each drooping slightly in
    pitch, then one steady lock tone on the same buzzer a fourth up at 2000 Hz, held 350 ms (the mark) [I], in a trace of
    a small room."""
    parts, at = [], 0.0
    for i in range(9):
        n = secs(0.045)
        parts.append((d.square(d.glide(n, 1530.0, 1480.0), width=0.35) * d.fade(np.ones(n), 0.002, 0.004), at, 0.0))
        at += 0.045 + np.interp(i, [0, 8], [0.22, 0.06])
    parts.append((_buzz(np.full(secs(0.35), 2000.0), 0.015), at, 0.0))
    x = d.saturate(d.bp(d.mono(d.layer(parts)), 700.0, 3500.0), 2.0)
    return d.finish(d.reverb(x, t60=0.2, mix=0.12, bright=0.5, pre_delay=0.003)), {"lock": at}


# ---------------------------------------------------------------- newtype
@preset("anime_newtype", "Flexatone psychic flash", "anime", "accent", level=-21.0, heard="kept", use="A sudden psychic flash or eerie insight; rattling")
def anime_newtype_flexatone(rng):
    """The sound is said to be a flexatone, a thin steel sheet bent by the thumb while two beaters rattle on it (one
    person's identification, relayed by a news site [S]). Built like a cartoon flexatone but higher, shorter and
    front-loaded: metal-bar partials (1, 2.76, 5.4), a pitch that leaps 1100 to 1480 Hz in the first 0.1 s and then
    swings 1050, 1350, 1150 Hz with a 7 Hz shiver, re-struck about 14 times a second with each strike re-exciting the
    sheet and the strikes thinning out, quiet beater ticks, a 0.4 s room [I]. The wide bend, the bar partials and the soft
    ticks are what make it a flexatone."""
    n = secs(1.2)
    t = np.arange(n) / SR
    f = _wobble(n, [(0.0, 1100.0), (0.1, 1480.0), (0.35, 1050.0), (0.6, 1350.0), (0.9, 1150.0), (1.2, 1200.0)])
    f = f * (1.0 + 0.02 * np.sin(2 * np.pi * 7.0 * t))
    env, ticks = np.zeros(n), np.zeros(n)
    m = secs(0.003)
    at = 0.0
    while at < 0.95:
        i = secs(at) if at else 0
        g = (1.0 if i == 0 else 0.7 * 10.0 ** (-0.8 * at)) * rng.uniform(0.8, 1.0)
        env[i:] = np.maximum(env[i:], g * d.perc(n - i, 0.001, 0.3))   # a new strike re-excites the sheet; it does not pile up
        ticks[i:i + m] += g * d.bp(d.noise(m + 64, rng), 2000.0, 4500.0)[64:] * d.decay(m, 0.003)
        at += 1.0 / 14.0 * rng.uniform(0.9, 1.1)
    x = (d.sine(f) + 0.3 * d.sine(2.758 * f) + 0.12 * d.sine(5.4 * f)) * env + ticks * 0.25
    return d.finish(d.reverb(x, t60=0.4, mix=0.15, bright=0.7))


@preset("anime_newtype", "Wobbling FM ping", "anime", "accent", level=-21.0, heard="kept", use="A sudden insight or eerie moment; one clean strike")
def anime_newtype_fm_ping(rng):
    """A single FM strike on 1100 Hz (ratio 1, index 1.5) with a 3.5 Hz vibrato of 6% that is at full depth 50 ms after
    the strike, ringing for about 1.6 s through a phaser and a tape echo [I]. The wobble has to be there at once: a vibrato
    that arrives after the strike has faded is heard as a steady pitch."""
    n = secs(1.5)
    t = np.arange(n) / SR
    f = 1100.0 * (1.0 + 0.06 * np.minimum(t / 0.05, 1.0) * np.sin(2 * np.pi * 3.5 * t))
    x = d.fm(f, 1.0, 1.5 * d.decay(n, 0.8), n) * d.perc(n, 0.001, 1.6)
    x = phaser(x, rate=0.8, depth=0.6, lo=600.0, hi=4000.0, mix=0.4)
    return d.finish(tape_echo(x, time=0.14, feedback=0.4, mix=0.3, tone=3500.0, repeats=5))


@preset("anime_newtype", "Whistle into bell clatter", "anime", "accent", level=-21.0, heard="kept", use="A sudden alarmed realisation; whistle into bell")
def anime_newtype_whistle_bell(rng):
    """The other published guess for the same sound (a columnist's, stated as a guess [S]): a sped-up slide whistle, a
    breathy sine sweeping 800 Hz up to the bell's own note, 2100 Hz, in 150 ms, then an alarm bell clattering 26 strikes a
    second for half a second from the moment the whistle arrives, through a faint phaser and a short plate [I]. The
    whistle stops on the bell's note and the clatter starts where it lands, so the two are heard as one sound."""
    at = 0.15
    n = secs(at + 0.03)
    f = _bend(n, 800.0, 2100.0, at)
    whistle = (d.sine(f) + 0.1 * d.sweep(d.noise(n, rng), "bp", f, q=6.0) * 6.0) * d.fade(np.ones(n), 0.01, 0.03)
    m = secs(0.3)
    hit = d.modal([2100.0, 2100.0 * 2.76, 2100.0 * 5.4], [0.3, 0.2, 0.12], [1.0, 0.6, 0.3], m, rng, 0.95)
    k = secs(0.5)
    train = np.zeros(k)
    for j in range(13):
        train[min(k - 1, secs(j / 26.0 * rng.uniform(0.97, 1.03)) if j else 0)] = rng.uniform(0.7, 1.0) * 0.86 ** j
    bell = signal.fftconvolve(train, hit)
    x = d.layer([(whistle, 0.0, -2.0), (bell, at, -6.0)])
    return d.finish(plate(phaser(x, rate=1.2, depth=0.5, lo=800.0, hi=5000.0, mix=0.3), 0.5, 0.15))


# ---------------------------------------------------------------- realise
@preset("anime_realize", "Two rising bell notes", "anime", "accent", level=-21.0, heard="kept", use="A character gets an idea; two rising notes")
def anime_realize_two_note(rng):
    """FM bells (ratio 2, index 1 falling in 200 ms) on E6 then B6 90 ms later, dry, each note scooping up three semitones
    into its pitch in 25 ms, the first damped as the second sounds [I]. Rung together in a room the two would be a held
    fifth, a doorbell. It is pitched (E and B): check it against a music bed. The mark is the second note."""
    gap = 0.09
    scoop = 2.0 ** (-3.0 / 12.0)
    n1, n2 = secs(gap + 0.03), secs(0.5)
    first = d.fade(fm_bell(_bend(n1, 1318.5 * scoop, 1318.5, 0.025), n1, 2.0, 1.0, 0.2, 0.45), 0.0, 0.03)
    second = fm_bell(_bend(n2, 1975.5 * scoop, 1975.5, 0.025), n2, 2.0, 1.0, 0.2, 0.45)
    return d.finish(d.layer([(first, 0.0, 0.0), (second, gap, -1.0)])), {"second": gap}


@preset("anime_realize", "'Pin!' idea ping", "anime", "accent", level=-21.0, heard="kept", use="A character gets an idea; one ping")
def anime_realize_pin(rng):
    """The light-bulb 'pin!': a sine gliding 1500 to 2600 Hz in 50 ms, then ringing for about a third of a second, with a
    little second harmonic and a soft tick on the front, dry [I]. `anime_sweat_drip` has the same shape, shorter."""
    n = secs(0.4)
    f = _bend(n, 1500.0, 2600.0, 0.05)
    x = (d.sine(f) + 0.2 * d.sine(2 * f)) * d.perc(n, 0.001, 0.38)
    m = secs(0.004)
    x[:m] += 0.3 * d.hp(d.noise(m, rng), 3000.0) * d.decay(m, 0.004)
    return d.finish(x)
