"""Ambiences: city streets, a theatre audience applauding, woods with birds, nights with owls, a 1980s office.

Every bed here is built periodic, so it loops with no crossfade at all: noise is made in the frequency domain (which
wraps by construction), slow level curves end where they began, events are written round the end of the buffer back
to the start, and the rooms are convolved circularly. Nothing is filtered in the time domain after that, or the seam
would break.

Numbers come from published sources and from measurements of field recordings on Wikimedia Commons, each named where
it is used. Only measurements were taken from the recordings; no recorded sample is in any preset.
"""
import numpy as np
from scipy import signal

import sfx_ambience
import sfx_compound  # noqa: F401  (registers the rain, crickets and typing recipes that some beds are built on)
import sfx_dsp as d
import sfx_recipes as R
from sfx_ambience import tint, unit
from sfx_dsp import SR, secs
from sfx_presets import preset, sound

sound("city_street", "City street")
sound("applause", "Applause")
sound("forest_birds", "Forest with birds")
sound("night_woods", "Night")
sound("office", "Office")

BANDS = np.array((63, 125, 250, 500, 1000, 2000, 4000, 8000, 14000), float)
C_AIR = 343.0


# ================================================================ helpers: building blocks that keep a loop a loop
def rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) + 1e-12


def at(x, level_db):
    """The layer at a given RMS level in dB, so a mix is written as a list of levels."""
    return x / rms(x) * d.db(level_db)


def pwander(n, rng, lo, hi, hold_lo, hold_hi):
    """A slow random curve that ends where it starts (a loop-safe `wander`): random targets eased with raised cosines."""
    holds = []
    while sum(holds) < n / SR:
        holds.append(rng.uniform(hold_lo, hold_hi))
    xs = np.concatenate([[0.0], np.cumsum(holds)]) * (n / SR / sum(holds)) * SR
    vs = rng.uniform(lo, hi, len(xs))
    vs[-1] = vs[0]
    i = np.arange(n)
    k = np.clip(np.searchsorted(xs, i, side="right") - 1, 0, len(xs) - 2)
    p = (i - xs[k]) / (xs[k + 1] - xs[k])
    return vs[k] + (vs[k + 1] - vs[k]) * (0.5 - 0.5 * np.cos(np.pi * p))


def wput(out, x, start, pos=0.0, gain=1.0):
    """Add an event to a loop buffer, wrapping round the end to the start. Mono events are panned with equal power."""
    n = len(out)
    x = x[:n]
    idx = (int(start) + np.arange(len(x))) % n
    if out.ndim == 1:
        out[idx] += d.mono(x) * gain
    elif x.ndim == 2:
        out[idx] += x * gain
    else:
        th = (pos + 1.0) * np.pi / 4.0
        out[idx, 0] += x * (gain * np.cos(th))
        out[idx, 1] += x * (gain * np.sin(th))


def pgain(x, curve):
    """Apply a gain curve over frequency, given as (Hz, dB) points joined on a log-frequency axis. Periodic: safe on a loop."""
    hz, g = np.array(curve, float).T
    def one(ch):
        f = np.maximum(np.fft.rfftfreq(len(ch), 1.0 / SR), 1.0)
        return np.fft.irfft(np.fft.rfft(ch) * 10.0 ** (np.interp(np.log2(f), np.log2(hz), g) / 20.0), len(ch))
    return d.per_channel(one, x)


def pband(x, lo=0.0, hi=0.0, order=2):
    """Zero-phase high-pass at lo and low-pass at hi with Butterworth slopes, done on the spectrum so a loop stays a loop."""
    def one(ch):
        f = np.maximum(np.fft.rfftfreq(len(ch), 1.0 / SR), 1e-3)
        g = np.ones_like(f)
        if lo:
            g /= np.sqrt(1.0 + (lo / f) ** (2 * order))
        if hi:
            g /= np.sqrt(1.0 + (f / hi) ** (2 * order))
        return np.fft.irfft(np.fft.rfft(ch) * g, len(ch))
    return d.per_channel(one, x)


def band_levels(x):
    """Octave-band levels in dB relative to the whole signal, on the same nine bands as `sfx.py compare`."""
    m = d.mono(x)
    p = np.abs(np.fft.rfft(m)) ** 2
    f = np.fft.rfftfreq(len(m), 1.0 / SR)
    tot = p[f >= 30].sum() + 1e-20
    return np.array([10 * np.log10(p[(f >= c / 1.414) & (f < c * 1.414)].sum() / tot + 1e-12) for c in BANDS])


def match(x, levels, amount=1.0, limit=18.0):
    """Pull the octave-band balance of x toward measured band levels (the numbers `compare` prints for a recording)."""
    for _ in range(2):
        gap = np.clip((np.asarray(levels, float) - band_levels(x)) * amount, -limit, limit)
        gap -= gap[np.asarray(levels) > -30].mean()
        x = pgain(x, [(20.0, gap[0])] + list(zip(BANDS, gap)) + [(22000.0, gap[-1])])
    return x


def roomc(x, t60, wet, bright=0.4, pre=0.02, seed=0):
    """Dry plus a room whose tail wraps round the loop (circular convolution), so the reverb of the end is under the start."""
    xs = d.stereo(x)
    n = len(xs)
    w = d.convolve(xs, d.reverb_ir(t60, bright, pre, seed))
    out, rem = w[:n].copy(), w[n:]
    while len(rem):
        out[:len(rem[:n])] += rem[:n]
        rem = rem[n:]
    return xs + out * wet


def spread_c(x, split=800.0, ms=13.0):
    """Mono bed to stereo with the lows kept in the middle and the highs shifted apart; periodic."""
    low = pband(x, hi=split, order=1)
    high, k = x - low, secs(ms / 1000.0)
    return np.stack([low + np.roll(high, -k), low + np.roll(high, k)], axis=1)


def done(x):
    """Last step of a loop: take out what is under 25 Hz on the spectrum and set the peak. No fades: the ends already meet."""
    return d.finish(pband(d.stereo(x), lo=25.0), fade_in=0, fade_out=0, dc=False, tail_db=None)


def peak_f(f, bw):
    """A resonance at f Hz, bw Hz wide (unity gain at its centre): one formant, one hand cavity, one frog's sac."""
    f = float(np.clip(f, 40.0, SR * 0.45))
    return signal.iirpeak(f, max(f / bw, 0.3), fs=SR)


def far(x, dist, top=9000.0, floor=1400.0):
    """Distance on a dry event, dist 0 (close) to 1 (far): duller and quieter. The room is added on a bus by the caller."""
    return d.lp(x, top * (floor / top) ** dist, 1) * float(np.exp(-2.6 * dist))


def tone(freq, h=(1.0, 0.07, 0.02)):
    """A whistle at a moving pitch with faint overtones: a pure sine is heard as a test tone, not a throat."""
    ph = 2 * np.pi * np.cumsum(np.asarray(freq, float)) / SR
    return sum(a * np.sin(k * ph) for k, a in enumerate(h, start=1))


def swell(m, attack, release):
    """A note's outline: raised-cosine in and out, flat between."""
    e = np.ones(m)
    a, r = min(secs(attack), m // 2), min(secs(release), m // 2)
    e[:a] = 0.5 - 0.5 * np.cos(np.pi * np.arange(a) / a)
    e[m - r:] = 0.5 + 0.5 * np.cos(np.pi * np.arange(r) / r)
    return e


def narrow(n, rng, f, width):
    """A band of noise `width` Hz wide round f: a tone that is never quite steady (a fan, a transformer), with no filter to ring."""
    spec = np.zeros(n // 2 + 1, complex)
    fr = np.fft.rfftfreq(n, 1.0 / SR)
    k = np.nonzero(np.abs(fr - f) < width * 2.5)[0]
    spec[k] = (rng.standard_normal(len(k)) + 1j * rng.standard_normal(len(k))) * np.exp(-0.5 * ((fr[k] - f) / (width / 2.0)) ** 2)
    return unit(np.fft.irfft(spec, n))


# ================================================================ city street
# Octave-band levels (63 Hz .. 14 kHz), in the form `sfx.py compare` prints them, measured on a field recording of a city
# intersection (Commons 'traffic-karl-liebknechtstrasse', CC BY-SA 3.0). In that recording the floor between cars sat 8 to 10 dB
# under an ordinary pass, a pass took about 5 s to arrive, and a bus was 20 dB over the floor with nearly all of it at 56 Hz.
ROAD_NEAR = (-12.0, -7.0, -8.0, -10.0, -6.0, -9.0, -11.0, -17.5, -25.0)     # while a car passes close by
ROAD_FAR = (-8.0, -5.2, -9.0, -8.0, -9.0, -12.0, -15.3, -24.0, -34.0)       # the floor between cars


def vehicle(rng, n, speed, dist, heavy=0.0, wet=0.0, direction=1.0, reach=12.0):
    """One vehicle going past a listener `dist` metres from its lane at `speed` m/s. Stereo, loudest in the middle.

    Tyre noise plus a quiet engine note. Geometry does the work: level falls as 1/r, distance takes the highs, the
    engine note drops in pitch as it passes. There is no ground-reflection copy on purpose: a copy a few ms late whose
    delay moves through the pass is a flanger, and on tyre hiss it was heard as flanged noise in the highs (a tyre at
    road level has almost no ground-reflection delay anyway).
    """
    half = min(reach * dist / speed, 0.47 * n / SR)
    m = secs(2 * half)
    t = np.arange(m) / SR - half
    along = speed * t
    r = np.sqrt(dist ** 2 + along ** 2)
    near = dist / r
    levels = np.array(ROAD_NEAR) + wet * np.array((0, 0, 0, 0, 1, 4, 9, 12, 12.0)) + heavy * np.array((7, 6, 3, 0, -1, -2, -3, -4, -4.0))
    tyres = tint(m, rng, levels) * (1.0 + 0.2 * unit(d.lp(rng.standard_normal(m), 9.0, 1)))
    f0 = rng.uniform(50.0, 60.0) if heavy > 0.5 else rng.uniform(60.0, 115.0)
    ph = 2 * np.pi * np.cumsum(f0 / (1.0 + speed * along / r / C_AIR)) / SR      # the pitch falls through the pass
    engine = sum(rng.lognormal(0.0, 0.5) * k ** -1.1 * np.sin(k * ph + rng.uniform(0, 6.28)) for k in range(1, 11))
    engine = d.lp(engine * (1.0 + 0.35 * unit(d.lp(rng.standard_normal(m), 28.0, 1))), 1200.0, 1)
    mix = tyres + at(engine, -11.0 + 21.0 * heavy)                  # measured: a bus is mostly its engine note
    y = d.lp(mix, 650.0, 1) * (1.0 - near ** 1.5) + mix * near ** 1.5
    edge = np.clip((1.0 - np.abs(t) / half) / 0.3, 0.0, 1.0)
    edge = 0.5 - 0.5 * np.cos(np.pi * edge)
    pos = direction * np.arctan(along / dist) / (np.pi / 2.0) * 0.85
    if rng.random() < 0.4 and heavy < 0.5:                      # an iron cover or a joint in the road under the wheels: two knocks, front and back axle
        for dt in (0.0, 2.7 / speed):
            k = secs(0.05)
            knock = d.lp(rng.standard_normal(k), 260.0, 2) * 4.0 + 0.35 * d.bp(rng.standard_normal(k), 2500.0, 9000.0, 1)
            i = int(np.clip(secs(half + dt + 0.5 * dist / speed), 0, m - k))
            y[i:i + k] += knock * np.exp(-np.arange(k) / (0.008 * SR)) * 0.5
    return d.pan(y * near * edge, pos)


def horn(rng, seconds, low=None):
    """A car horn some way off: two reedy notes about a third apart (cars carry a pair of horns), dulled by distance."""
    m = secs(seconds)
    low = low or rng.uniform(335.0, 400.0)                      # measured on a recorded car horn: 351 Hz, with a strong band at 3.1 to 3.5 kHz
    wave = sum(d.square(f * rng.uniform(0.997, 1.003), m, width=0.32, phase=rng.random()) for f in (low, low * rng.uniform(1.19, 1.26)))
    wave = np.tanh(wave * 1.5)
    y = d.lp(d.hp(wave + 2.5 * signal.lfilter(*peak_f(3300.0, 600.0), wave), 300.0, 1), 5000.0, 2) * swell(m, 0.012, 0.06)
    return y * (1.0 + 0.05 * np.sin(2 * np.pi * 31.0 * np.arange(m) / SR))


def siren(rng, seconds, period=4.6, lo=640.0, hi=1480.0):
    """A wailing siren far away: the pitch climbs faster than it falls, a clipped wave through a wide band near 1.5 kHz
    (after the siren in Farnell's Designing Sound, with the range narrowed to a street siren's)."""
    m = secs(seconds)
    p = (np.arange(m) / SR / period + rng.random()) % 1.0
    up = 0.42
    shape = np.where(p < up, 1.0 - (1.0 - p / up) ** 2, ((1.0 - p) / (1.0 - up)) ** 1.6)
    wave = np.clip(d.saw(lo * (hi / lo) ** shape) * 3.0, -0.6, 0.6)
    return sfx_ambience.bpq(wave, 1500.0, 1.2)


def _city(rng, seconds, roar_db, passes, wet=0.0, roar_top=0.0, canyon=0.14):
    """Road roar plus a list of passes: (time 0..1 of the loop, speed m/s, distance m, heavy 0..1)."""
    n = secs(seconds)
    roar = tint(n, rng, np.array(ROAD_FAR) - roar_top * np.array((0, 0, 0, 1, 3, 6, 9, 12, 12.0)))
    roar = roar * pwander(n, rng, 0.7, 1.25, 2.0, 6.0) + 0.5 * tint(n, rng, ROAD_FAR) * pwander(n, rng, 0.4, 1.3, 1.5, 4.0)
    cars = np.zeros((n, 2))
    for when, speed, dist, heavy in passes:
        v = vehicle(rng, n, speed, dist, heavy, wet, direction=rng.choice([-1.0, 1.0]))
        wput(cars, v, int(when * n) - len(v) // 2, gain=min(1.0, 7.0 / dist))             # level falls as 1/r
    cars = roomc(cars, 1.1, canyon, bright=0.3, pre=0.045, seed=int(rng.integers(1 << 30)))   # the slap of the street's walls
    return n, spread_c(unit(roar), 600.0) * d.db(roar_db), cars


def _uneven(rng, count, lo=0.0, hi=1.0, gap=0.04):
    """Times in lo..hi that are not evenly spaced and not on top of each other."""
    while True:
        t = np.sort(rng.uniform(lo, hi, count))
        if count < 2 or np.min(np.diff(np.concatenate([t, [t[0] + 1.0]]))) > gap:
            return t


@preset("city_street", "Busy, horns, far siren", "realistic", "bed", level=-25.0, heard="kept",
        use="A busy city street by day; horns, a far siren", loops=True)
def city_street_busy_horns_siren(rng):
    """A road-noise floor under sixteen vehicles at uneven times, two of them heavy: tyre noise and an engine note per
    car, with level, dullness and the engine's pitch drop worked out from the car's distance as it passes, and the band
    balances of the floor and of a close pass following a field recording of a city intersection. Over it, four short
    honks some way off (two reedy notes about a third apart, the lower near 350 Hz with a hard band at 3.3 kHz as
    measured on a recorded car horn, dulled), and a wailing siren that swells and fades in the middle of the loop
    without ever coming close (640 to 1480 Hz, rising faster than it falls, built like Farnell's siren). The horns and
    siren have a short, dark echo off the street's walls, no long tail."""
    close = [(t, rng.uniform(9.0, 15.0), rng.uniform(6.0, 11.0), float(i in (1, 5))) for i, t in enumerate(_uneven(rng, 7, gap=0.06))]
    mid = [(t, rng.uniform(10.0, 17.0), rng.uniform(20.0, 38.0), 0.0) for t in _uneven(rng, 9)]
    n, roar, cars = _city(rng, 20.0, -7.0, close + mid)
    far_bus = np.zeros((n, 2))
    for when, length in ((0.12, 0.35), (0.155, 0.16), (0.62, 0.55), (0.86, 0.22)):
        wput(far_bus, d.lp(horn(rng, length), rng.uniform(1300.0, 2000.0), 1), int(when * n), rng.uniform(-0.7, 0.7), rng.uniform(0.5, 1.0))
    s = siren(rng, 11.0)
    s = d.lp(s, 1900.0, 2) * np.sin(np.pi * np.arange(len(s)) / len(s)) ** 2
    wail = np.zeros((n, 2))
    wput(wail, d.pan(s, np.linspace(-0.6, 0.2, len(s))), int(0.3 * n))
    far_bus = roomc(far_bus, 0.7, 0.3, bright=0.1, pre=0.04, seed=3)          # outdoors: a short, dark slap off the walls, no hall
    wail = roomc(wail, 0.9, 0.4, bright=0.1, pre=0.05, seed=4)
    k = rms(roar + cars)
    return done(roar + cars + far_bus / rms(far_bus) * k * d.db(-17.0) + wail / rms(wail) * k * d.db(-15.0))


@preset("city_street", "Wet road in rain", "realistic", "bed", level=-25.0, heard="kept",
        use="A city street in the rain; cars hiss past", loops=True)
def city_street_wet_rain(rng):
    """Nine vehicles over the road-noise floor, built as on the busy street, with every pass brightened by spray (tyre
    noise lifted 4 to 12 dB above 2 kHz, where a wet road hisses; the amount is a guess, not measured on a wet road),
    over the skill's `rain` recipe at a light setting."""
    close = [(t, rng.uniform(9.0, 14.0), rng.uniform(6.0, 10.0), 0.0) for t in _uneven(rng, 5, gap=0.1)]
    mid = [(t, rng.uniform(10.0, 15.0), rng.uniform(22.0, 36.0), 0.0) for t in _uneven(rng, 4)]
    n, roar, cars = _city(rng, 18.0, -11.0, close + mid, wet=1.0)
    rain = R.render("rain", seed=int(rng.integers(1 << 30)), seconds=18.0, amount=0.35, drops=0.35)[0]
    return done(roar + cars + rain / rms(rain) * rms(roar + cars) * d.db(-10.0))


@preset("city_street", "High window, night", "cinematic", "bed", level=-27.0, heard="kept",
        use="City at night heard from a high apartment window", loops=True)
def city_street_high_window_night(rng):
    """Only what reaches a high window: the road roar with everything above 500 Hz taken down, breathing slowly, two
    long far passes, one far horn and a siren a long way off under a 3 s echo."""
    passes = [(t, rng.uniform(13.0, 17.0), rng.uniform(60.0, 90.0), float(i == 0)) for i, t in enumerate(_uneven(rng, 2, gap=0.3))]
    n, roar, cars = _city(rng, 20.0, -10.0, passes, roar_top=1.3, canyon=0.4)
    far_bus = np.zeros((n, 2))
    wput(far_bus, d.lp(horn(rng, 0.5), 1100.0, 1), int(0.78 * n), -0.3)
    s = siren(rng, 9.0, period=5.2)
    wput(far_bus, d.lp(s, 1300.0, 2) * np.sin(np.pi * np.arange(len(s)) / len(s)) ** 2 * 0.7, int(0.2 * n), 0.4)
    far_bus = roomc(far_bus, 3.0, 2.0, bright=0.15, pre=0.15, seed=5)
    return done(roar + pband(cars, hi=900.0, order=1) + far_bus / rms(far_bus) * rms(roar) * d.db(-16.0))


# ================================================================ applause
# ClaPD (Jylha and Erkut, DAFx-08, table 1): the hand-cavity resonance of eight ways of holding the hands, as
# (centre Hz, its spread, -3 dB width Hz, its spread, gain). Cupped hands ring low, flat hands high.
CLAPS = ((1364, 333, 188, 54, 27.2), (774, 448, 139, 7, 13.8), (1562, 257, 375, 94, 19.5), (775, 39, 137, 15, 22.2),
         (1355, 57, 222, 53, 24.0), (1452, 12, 183, 40, 13.8), (500, 178, 91, 27, 33.8), (984, 396, 137, 36, 11.3))
# Band balance of a full audience applauding, measured on a field recording (Commons 'clapping-then-leaving', CC0): bright,
# nothing under 250 Hz, and steady (its bands move less than plain noise does; its end dies away over about 3 s).
APPLAUSE_HALL = (-53.0, -38.8, -19.1, -11.0, -4.6, -3.3, -11.3, -14.4, -23.2)
# Four of the eight hand shapes ring at 1.35 to 1.56 kHz, and a clap that rings that high was heard as fake. No hand rings above this.
LOW_CLAP = 1100.0


def clap_track(rng, base, times, amps):
    """Every clap of one pair of hands (or of one block of far seats): bursts of noise a few ms long through that
    person's hand-cavity resonance, with some of the broadband slap left in. A pair of hands drawn with a shape that
    rings above LOW_CLAP Hz gets one of the lower shapes instead, so every hand rings low."""
    n = len(base)
    i = int(rng.integers(len(CLAPS)))
    lows = [c for c in CLAPS if c[0] < LOW_CLAP]
    f0, df, bw0, dbw, g = lows[i % len(lows)] if CLAPS[i][0] >= LOW_CLAP else CLAPS[i]
    f = float(np.clip(rng.normal(f0, df * 0.5), 380.0, LOW_CLAP))
    bw = float(np.clip(rng.normal(bw0, dbw), 80.0, 450.0))
    imp = np.zeros(n)
    np.add.at(imp, np.asarray(times, int) % n, amps)
    env = signal.lfilter([1.0], [1.0, -np.exp(-1.0 / (rng.uniform(0.0015, 0.004) * SR))], imp)   # an anechoic clap is about 5 ms long
    src = np.roll(base, int(rng.integers(n))) * env
    return signal.lfilter(*peak_f(f, bw), src) * (g / 20.0) * 4.0 + (src - d.lp(src, 1200.0, 1)) * 0.5


def audience(rng, n, people, blocks=0, block_rate=60.0, depth=(0.0, 1.0)):
    """Clapping people, as a loop: dry stereo and the send to the room. Each person keeps their own hands, pace (1.5 to
    4.6 claps a second, typically 2.6: Jylha et al. 2012) and place, and each pace fits the loop a whole number of times.
    `blocks` are far sections heard as a wash, `block_rate` claps a second each."""
    base = rng.standard_normal(n)
    dry, send = np.zeros((n, 2)), np.zeros((n, 2))
    L = n / SR
    for i in range(people + blocks):
        dist = rng.uniform(*depth) if i < people else rng.uniform(0.8, 1.0)
        if i < people:
            rate = float(np.clip(rng.lognormal(np.log(2.6), 0.25), 1.5, 4.6))
            count = max(2, int(round(L * rate)))
            period = L / count
            t = (np.arange(count) + rng.random()) * period + rng.normal(0.0, 0.035 * period, count)
            amps = (1.0 + 0.15 * rng.standard_normal(count)) * pwander(n, rng, 0.6, 1.0, 1.5, 5.0)[(t * SR).astype(int) % n]
            level = rng.lognormal(0.0, 0.45)
        else:
            count = rng.poisson(block_rate * L)
            t = rng.uniform(0.0, L, count)
            amps = rng.lognormal(0.0, 0.5, len(t))
            level = 1.0
        if len(t) == 0:
            continue
        v = clap_track(rng, base, (t * SR).astype(int), amps)
        v = d.lp(v, 12000.0 * (2500.0 / 12000.0) ** dist, 1) * np.exp(-2.2 * dist) * level
        p = d.pan(v, rng.uniform(-0.95, 0.95))
        dry += p * (1.0 - 0.7 * dist)
        send += p * (0.3 + 1.0 * dist)
    return dry, send


@preset("applause", "Theatre, low claps", "realistic", "bed", level=-24.0, heard="kept",
        use="A theatre audience applauding", loops=True)
def applause_theatre_low(rng):
    """160 separate clappers plus eighteen far blocks of seats as washes of claps (about 700 more people), in a 1.4 s
    hall, balanced to a field recording of an audience. Each clapper has one of the hand shapes measured for ClaPD,
    only the four that ring low (resonances 500 to 1100 Hz), claps of a few milliseconds, and a personal pace near 2.6
    a second with 3.5% timing jitter."""
    n = secs(14.0)
    dry, send = audience(rng, n, 160, blocks=18, block_rate=100.0, depth=(0.35, 1.0))
    return done(match(dry + (roomc(send, 1.4, 0.8, bright=0.4, pre=0.02, seed=22) - send), APPLAUSE_HALL, 0.8))


# ================================================================ birds
def note(f0, f1, seconds, curve=1.0, h=(1.0, 0.07, 0.02), attack=0.012, release=0.03, wobble=0.0, rng=None):
    """One whistled note gliding from f0 to f1. wobble shakes the pitch a little, as a live throat does."""
    m = secs(seconds)
    f = d.glide(m, f0, f1, curve)
    if wobble and rng is not None:
        f = f * (1.0 + wobble * unit(d.lp(rng.standard_normal(m + 64), 40.0, 1))[64:])
    return tone(f, h) * swell(m, attack, release)


def seq(parts):
    """Lay notes end to end: parts is a list of (signal, gap after it in seconds)."""
    out = np.zeros(sum(len(x) + secs(g) for x, g in parts))
    i = 0
    for x, g in parts:
        out[i:i + len(x)] += x
        i += len(x) + secs(g)
    return out


def bird_two_note(rng, me):
    """A repeated two-note call, high then low ('tea-cher, tea-cher'), three to six times. The two pitches, about 4.3 and
    3.5 kHz, were measured on a great tit recording (Commons XC408050); the note lengths, about 130 ms, are working values."""
    hi, lo = me["f"] * 1.0, me["f"] * me["step"]
    parts = []
    for _ in range(int(rng.integers(3, 7))):
        j = rng.uniform(0.985, 1.015)
        parts.append((note(hi * j, hi * j * 0.97, 0.11 * me["pace"], rng=rng, wobble=0.004), 0.035 * me["pace"]))
        parts.append((note(lo * j * 1.02, lo * j, 0.14 * me["pace"], rng=rng, wobble=0.004) * 0.85, 0.07 * me["pace"]))
    return seq(parts)


def bird_trill(rng, me):
    """A dry trill: one short down-slurred chip repeated 12 to 20 times a second for one to two and a half seconds."""
    rate = me["rate"] * rng.uniform(0.95, 1.05)
    count = int(rng.uniform(1.0, 2.5) * rate)
    parts = []
    for i in range(count):
        swellv = np.sin(np.pi * (i + 0.5) / count) ** 0.4
        parts.append((note(me["f"] * 1.22, me["f"] * 0.85, 0.5 / rate, curve=0.7, h=(1.0, 0.12, 0.04), attack=0.004, release=0.012) * swellv, 0.5 / rate))
    return seq(parts)


def bird_warble(rng, me):
    """A slow fluting warble: three to seven mellow notes between 1.6 and 3.4 kHz, each sliding its own way, sometimes ending
    in a thin high twitter. Measured on a woodland recording (Commons 'Birdsong Bourne Woods', CC BY-SA 4.0): fluted notes 200 to
    270 ms long that slide by up to a quarter (2940 down to 2390 Hz, 2540 up to 2940), in phrases under a second, every 3 s or so."""
    parts = []
    f = me["f"] * rng.uniform(0.9, 1.2)
    for _ in range(int(rng.integers(3, 8))):
        g = f * rng.uniform(0.8, 1.22)
        parts.append((note(f, g, rng.uniform(0.12, 0.28), curve=rng.uniform(0.5, 2.0), h=(1.0, 0.16, 0.05), attack=0.02, release=0.04, wobble=0.006, rng=rng)
                      * rng.uniform(0.6, 1.0), rng.uniform(0.02, 0.09)))
        f = float(np.clip(g * rng.uniform(0.8, 1.25), me["f"] * 0.7, me["f"] * 1.45))
    if rng.random() < 0.6:
        for _ in range(int(rng.integers(3, 8))):
            a = rng.uniform(5200.0, 7600.0)
            parts.append((note(a, a * rng.uniform(0.75, 1.3), rng.uniform(0.03, 0.07), attack=0.006, release=0.012) * 0.25, rng.uniform(0.01, 0.04)))
    return seq(parts)


def bird_silver(rng, me):
    """A fast silvery song: fifteen to thirty thin quick notes from 3 to 7.5 kHz in little runs and trills (robin-like; unsourced)."""
    parts = []
    f = me["f"]
    for _ in range(int(rng.integers(4, 8))):
        kind = rng.random()
        if kind < 0.4:                                          # a little run of the same note
            g = f * rng.uniform(0.8, 1.3)
            for _ in range(int(rng.integers(3, 7))):
                parts.append((note(g * 1.08, g * 0.94, 0.035, attack=0.005, release=0.012) * 0.8, 0.02))
        else:
            for _ in range(int(rng.integers(2, 5))):
                g = f * rng.uniform(0.7, 1.5)
                parts.append((note(g, g * rng.uniform(0.7, 1.4), rng.uniform(0.05, 0.16), curve=rng.uniform(0.5, 2.0), attack=0.008, release=0.02, wobble=0.004, rng=rng), rng.uniform(0.015, 0.05)))
        parts[-1] = (parts[-1][0], rng.uniform(0.06, 0.2))
        f = float(np.clip(f * rng.uniform(0.8, 1.25), 3000.0, 7500.0))
    return seq(parts)


def bird_cuckoo(rng, me):
    """Cuckoo: two soft hooting notes, the second about a third lower, the pair every 1.0 to 1.5 s in a short run (interval and
    pace from a species account)."""
    hi = me["f"]
    parts = []
    for _ in range(int(rng.integers(3, 7))):
        j = rng.uniform(0.99, 1.01)
        parts.append((note(hi * j * 0.97, hi * j, 0.13, h=(1.0, 0.2, 0.06, 0.02), attack=0.03, release=0.05), 0.17))
        parts.append((note(hi * j * me["step"] * 1.015, hi * j * me["step"] * 0.985, 0.24, h=(1.0, 0.2, 0.06, 0.02), attack=0.03, release=0.09) * 0.9, me["gap"] * rng.uniform(0.95, 1.05)))
    return seq(parts)


def bird_drum(rng, me):
    """A woodpecker drumming on a dead limb: knocks at about 15 a second (downy 12 to 17, pileated about 15: species accounts),
    a roll that speeds up slightly and trails away. Measured on a pileated woodpecker recording (Commons XC71727, CC BY-SA 3.0):
    18 knocks in 1.2 s, 15 a second, slowing over the last three, nearly all the energy at 500 Hz to 1.4 kHz, each knock gone in 38 ms."""
    rate, length = me["rate"], me["length"] * rng.uniform(0.85, 1.15)
    count = int(rate * length)
    f = me["f"] * rng.uniform(0.97, 1.03)
    out = np.zeros(secs(length + 0.25))
    t = 0.0
    for i in range(count):
        p = i / count
        k = d.modal([f, f * 1.83, f * 2.9, f * 4.3], [0.045, 0.03, 0.02, 0.012], [1.0, 0.7, 0.45, 0.3], secs(0.07), rng, hardness=0.75)
        tick = secs(0.004)
        k[:tick] += rng.standard_normal(tick) * np.exp(-5.0 * np.arange(tick) / tick) * 0.12
        amp = (0.55 + 0.45 * np.sin(np.pi * min(p * 1.6, 1.0) ** 0.7)) * (1.0 - 0.65 * max(p - 0.6, 0.0) / 0.4) * rng.uniform(0.9, 1.0)
        out[secs(t):secs(t) + len(k)] += k * amp
        t += 1.0 / rate * (1.06 - 0.12 * p + 0.5 * max(p - 0.85, 0.0) / 0.15) * rng.uniform(0.97, 1.03)
    return out


def bird_coo(rng, me):
    """A pigeon's coo: five hollow low notes, 'hoo HOO-hoo, hoo-hoo', near 480 Hz, breathy (rhythm and pitch from memory)."""
    f = me["f"]
    parts = []
    for dur, lift, amp, gap in ((0.28, 0.96, 0.6, 0.12), (0.5, 1.06, 1.0, 0.05), (0.3, 0.98, 0.8, 0.35), (0.3, 1.0, 0.7, 0.08), (0.38, 0.95, 0.75, 0.9)):
        m = secs(dur)
        g = f * lift * (1.0 + 0.05 * np.sin(np.pi * np.linspace(0, 1, m)))
        x = tone(g, (1.0, 0.25, 0.05)) * (1.0 + 0.25 * np.sin(2 * np.pi * rng.uniform(16, 22) * np.arange(m) / SR))
        x += narrow(m, rng, f * lift, 160.0) * 0.35
        parts.append((x * swell(m, 0.06, 0.1) * amp, gap))
    return seq(parts)


def bird_tsip(rng, me):
    """Contact calls of small birds: one to four thin high 'tsip's, each a fast down-slur near 7 kHz."""
    parts = [(note(me["f"] * rng.uniform(1.05, 1.2), me["f"] * rng.uniform(0.8, 0.9), rng.uniform(0.025, 0.05), attack=0.004, release=0.012), rng.uniform(0.08, 0.3))
             for _ in range(int(rng.integers(1, 5)))]
    return seq(parts)


def bird_cheep(rng, me):
    """A sparrow's cheep: a buzzy up-then-down chirp near 4 kHz, about 90 ms, in ones, twos and threes."""
    parts = []
    for _ in range(int(rng.integers(1, 4))):
        m = secs(rng.uniform(0.07, 0.1))
        x = np.linspace(0.0, 1.0, m)
        f = me["f"] * (0.8 + 0.45 * np.sin(np.pi * x ** 0.7) ** 1.2)
        parts.append((d.fm(f, 0.5, 0.9 * np.sin(np.pi * x)) * swell(m, 0.008, 0.02) * rng.uniform(0.7, 1.0), rng.uniform(0.09, 0.22)))
    return seq(parts)


# what each kind of bird is: its voice, its pitch in Hz, how long it waits between phrases in seconds, and its own numbers
SPECIES = {
    "two_note": (bird_two_note, lambda r: dict(f=r.uniform(4100.0, 4600.0), step=r.uniform(0.79, 0.83), pace=r.uniform(0.9, 1.15)), (2.5, 4.5)),
    "trill": (bird_trill, lambda r: dict(f=r.uniform(3800.0, 5200.0), rate=r.uniform(12.0, 20.0)), (4.0, 9.0)),
    "warble": (bird_warble, lambda r: dict(f=r.uniform(1900.0, 2600.0)), (2.0, 4.5)),
    "silver": (bird_silver, lambda r: dict(f=r.uniform(4000.0, 5500.0)), (2.0, 5.0)),
    "cuckoo": (bird_cuckoo, lambda r: dict(f=r.uniform(570.0, 610.0), step=r.uniform(0.80, 0.84), gap=r.uniform(0.7, 1.0)), (6.0, 12.0)),
    "drum": (bird_drum, lambda r: dict(f=r.uniform(850.0, 1200.0), rate=r.uniform(13.0, 17.0), length=0.8), (5.0, 11.0)),
    "big_drum": (bird_drum, lambda r: dict(f=r.uniform(560.0, 720.0), rate=15.0, length=1.25), (8.0, 14.0)),
    "coo": (bird_coo, lambda r: dict(f=r.uniform(440.0, 520.0)), (4.0, 9.0)),
    "tsip": (bird_tsip, lambda r: dict(f=r.uniform(6200.0, 7800.0)), (1.0, 5.0)),
    "cheep": (bird_cheep, lambda r: dict(f=r.uniform(3600.0, 4400.0)), (0.6, 2.5)),
}
# Leaves and air under the birds: soft, with nothing steady above 2 kHz. A working balance: the bird recordings measured had their
# lows filtered off or were in gardens. One of them (a blackbird in a garden) puts each low band about 15 dB under the song's band,
# which is where the bed is levelled.
FOREST_AIR = (-15.0, -10.0, -8.0, -8.0, -10.0, -14.0, -20.0, -28.0, -36.0)
LEAVES = (-40.0, -34.0, -26.0, -18.0, -11.0, -6.0, -5.0, -9.0, -18.0)


def _forest(rng, seconds, cast, bed_db=-28.0, tail=1.1, gusts=1.0):
    """A wood: cast is a list of (species, how far 0..1, busyness). Each bird sits in one place and repeats its own phrases
    with its own small variations, waiting its own time between them. Returns the loop."""
    n = secs(seconds)
    dry, send = np.zeros((n, 2)), np.zeros((n, 2))
    for kind, dist, busy in cast:
        fn, make, (lo, hi) = SPECIES[kind]
        me, pos = make(rng), rng.uniform(-0.9, 0.9)
        t = rng.uniform(0.0, hi / busy)
        loud = rng.uniform(0.6, 1.0)
        while t < seconds:
            x = far(fn(rng, me), dist, 14000.0, 3500.0) * loud * rng.uniform(0.8, 1.0)
            if t + len(x) / SR > seconds + 0.0 and len(x) > n:
                break
            wput(dry, x, secs(t), pos, 1.0 - 0.5 * dist)
            wput(send, x, secs(t), pos, 0.25 + 0.9 * dist)
            t += len(x) / SR + rng.uniform(lo, hi) / busy
    birds = dry + (roomc(send, tail, 0.5, bright=0.5, pre=0.03, seed=int(rng.integers(1 << 30))) - send)
    gust = pwander(n, rng, 0.25, 1.0, 2.5, 7.0) ** 1.5
    air = spread_c(tint(n, rng, FOREST_AIR) * (0.7 + 0.5 * gust), 500.0)
    leaves = tint(n, rng, LEAVES) * gust * pwander(n, rng, 0.5, 1.0, 0.3, 1.2)       # the leaves only speak when the air moves
    rustle = np.stack([leaves, np.roll(leaves, secs(0.017)) * 0.8 + 0.6 * tint(n, rng, LEAVES) * gust * pwander(n, rng, 0.4, 1.0, 0.3, 1.2)], axis=1)
    bed = air / rms(air) + rustle / rms(rustle) * d.db(-7.0 + 4.0 * (gusts - 1.0))
    return birds / np.max(np.abs(birds)) + bed / rms(bed) * d.db(bed_db)


@preset("forest_birds", "Daytime wood", "realistic", "bed", level=-24.0, heard="kept",
        use="Outdoors in a wood or park by day", loops=True)
def forest_birds_day(rng):
    """Nine birds, each in its own place and distance with its own pitch and waiting time: a two-note caller, a trill,
    two fluting warblers, a quick silvery singer, a far cuckoo, a woodpecker drum roll, a pigeon cooing and small 'tsip'
    calls, in a 1.1 s woodland echo over a soft bed of air and leaves that stir with the gusts."""
    cast = [("two_note", 0.35, 1.0), ("trill", 0.5, 1.0), ("warble", 0.2, 1.0), ("warble", 0.75, 1.0), ("silver", 0.45, 1.0), ("cuckoo", 0.85, 1.0),
            ("drum", 0.6, 1.0), ("coo", 0.55, 1.0), ("tsip", 0.3, 1.0)]
    return done(_forest(rng, 20.0, cast))


@preset("forest_birds", "Deep quiet wood", "realistic", "bed", level=-26.0, heard="kept",
        use="A quiet, lonely wood; few birds, mostly air", loops=True)
def forest_birds_sparse(rng):
    """Mostly air and leaves. Far off, a cuckoo, a pigeon cooing and a big woodpecker's roll (rate, length and pitch
    band measured on a recording); nearer, one warbler now and then and a few 'tsip' calls. Long gaps, a longer echo."""
    cast = [("cuckoo", 0.9, 1.3), ("big_drum", 0.8, 1.2), ("warble", 0.5, 0.6), ("tsip", 0.4, 0.5), ("coo", 0.85, 0.6)]
    return done(_forest(rng, 20.0, cast, bed_db=-22.0, tail=1.6, gusts=1.3))


@preset("forest_birds", "Dawn chorus", "realistic", "bed", level=-24.0, heard="kept",
        use="Early morning in the country; many birds singing", loops=True)
def forest_birds_dawn_chorus(rng):
    """Twenty-two birds singing over each other with short waits: several of each singer (two-note callers, trills,
    warblers, silvery singers), tsips and cheeps, a cuckoo and a woodpecker behind, pigeons cooing. Little wind."""
    cast = ([("two_note", rng.uniform(0.2, 0.9), 1.6) for _ in range(3)] + [("trill", rng.uniform(0.3, 0.9), 1.5) for _ in range(3)]
            + [("warble", rng.uniform(0.1, 0.9), 1.8) for _ in range(4)] + [("silver", rng.uniform(0.2, 0.9), 1.8) for _ in range(4)]
            + [("tsip", rng.uniform(0.2, 0.7), 1.5) for _ in range(3)] + [("cheep", rng.uniform(0.3, 0.8), 1.2) for _ in range(2)]
            + [("cuckoo", 0.9, 1.2), ("drum", 0.7, 1.0), ("coo", 0.6, 1.2)])
    return done(_forest(rng, 20.0, cast, bed_db=-31.0, gusts=0.6))


@preset("forest_birds", "Anime morning sparrows", "anime", "bed", level=-23.0, heard="kept",
        use="Waking up on a sunny morning in an anime", loops=True)
def forest_birds_anime_morning(rng):
    """The stock 'morning' of anime: two or three sparrows cheeping in ones, twos and threes (a buzzy FM chirp rising
    and falling round 4 kHz, about 90 ms), close and bright with a short echo, one two-note caller behind them, and
    almost no bed."""
    cast = [("cheep", 0.1, 1.0), ("cheep", 0.3, 0.8), ("cheep", 0.5, 0.6), ("two_note", 0.7, 0.6)]
    return done(_forest(rng, 12.0, cast, bed_db=-36.0, tail=0.6, gusts=0.5))



@preset("forest_birds", "Summer insects, few birds", "realistic", "bed", level=-26.0, heard="kept",
        use="A hot summer afternoon outdoors; insects buzzing", loops=True)
def forest_birds_summer_insects(rng):
    """Fitted to a field recording of a forest in summer, which turned out to be insects, not birds: a steady band of
    insect song round 2.7 kHz with fainter bands at 3.7 and 4.6 kHz, and a second insect far above it at 9 to 11 kHz
    that pulses about once a second. Over that, five birds from the same voices as the other woods, and almost nothing
    below 1 kHz, as in the recording."""
    n = secs(20.0)
    drone = (narrow(n, rng, 2750.0, 330.0) + narrow(n, rng, 3700.0, 450.0) * d.db(-12.0) + narrow(n, rng, 4600.0, 600.0) * d.db(-15.0)) \
        * pwander(n, rng, 0.94, 1.0, 2.0, 6.0)
    high = narrow(n, rng, 10000.0, 1800.0) * 0.35
    t = rng.uniform(0.0, 1.0)
    while t < 20.0:                                             # the upper insects swell about once a second over their own steady hiss
        m = secs(rng.uniform(0.45, 0.7))
        wput(high, narrow(m, rng, rng.uniform(9600.0, 10400.0), 1500.0) * np.hanning(m) ** 0.6 * rng.uniform(0.6, 1.0), secs(t))
        t += rng.uniform(0.95, 1.25)
    insects = np.stack([drone + np.roll(high, secs(0.004)) * d.db(-21.0), np.roll(drone, secs(0.011)) * 0.9 + high * d.db(-21.0)], axis=1)
    cast = [("warble", 0.5, 0.8), ("two_note", 0.6, 0.8), ("tsip", 0.6, 0.6), ("cuckoo", 0.9, 1.0), ("silver", 0.8, 0.6)]
    birds = _forest(rng, 20.0, cast, bed_db=-40.0, gusts=0.5)
    return done(insects / rms(insects) * d.db(-19.0) + birds)


# ================================================================ night_woods: owls and crickets
def owl_hoot(rng, f0=310.0, pattern=None):
    """A great horned owl's phrase, 'hoo, hu-hooo, hooo, hoo'. Measured on a field recording (Commons XC450919, CC BY-SA 4.0):
    an almost pure tone near 310 Hz, each hoot arching up about 3% and sagging 6 to 8% by its end; a 130 ms hoot, then at
    0.36 s a quick double one 420 ms long, a 400 ms hoot at 1.41 s and a 240 ms one at 2.18 s; the phrase came every 8 s."""
    pattern = pattern or ((0.14, 0.8, 0.22), (0.11, 0.85, 0.025), (0.3, 1.0, 0.62), (0.4, 1.0, 0.37), (0.25, 0.8, 0.0))
    parts = []
    for dur, amp, gap in pattern:
        m = secs(dur * rng.uniform(0.94, 1.06))
        x = np.linspace(0.0, 1.0, m)
        f = f0 * rng.uniform(0.992, 1.008) * (0.985 + 0.05 * np.sin(np.pi * x ** 0.6) - 0.065 * x)
        v = tone(f, (1.0, 0.02, 0.012)) * (1.0 + 0.05 * unit(d.lp(rng.standard_normal(m), 25.0, 1)))     # the overtone at 870 Hz was 37 dB down
        v += narrow(m, rng, f0, 120.0) * 0.12
        parts.append((v * np.sin(np.pi * np.clip(x, 0, 1) ** 0.55) ** 1.2 * amp, gap * rng.uniform(0.92, 1.08)))
    return seq(parts)


# A male tawny owl's hoot, measured every 25 to 40 ms on a field recording (Commons XC494801, CC BY-SA 4.0, a bird about 20 m off):
# (seconds, pitch as a share of 940 Hz, level dB). The long first note starts near 1 kHz and sags slowly, dropping away as it fades.
TAWNY_LONG = ((0.0, 0.88, -23), (0.04, 1.055, -12), (0.08, 1.066, -6), (0.12, 1.038, -8), (0.16, 1.025, -5), (0.2, 1.02, -3.4), (0.24, 1.02, -1.3),
              (0.28, 1.018, 0), (0.36, 1.009, 0), (0.44, 0.999, -2), (0.48, 0.998, -4.6), (0.52, 0.989, -1.8), (0.6, 0.986, -0.7), (0.68, 0.985, -2.8),
              (0.76, 0.982, -2.5), (0.84, 0.977, -0.3), (0.88, 0.968, -2.8), (0.92, 0.955, -6.7), (0.96, 0.901, -12), (1.0, 0.853, -11.7),
              (1.04, 0.762, -19), (1.08, 0.744, -26), (1.1, 0.74, -40))
# The last part, 'hu, hu, hu-hooooo': three quick notes about six a second, each dipping in pitch and level, running into a long note.
TAWNY_QUAVER = ((0.0, 0.85, -18), (0.025, 0.998, -10.8), (0.05, 1.014, -5.2), (0.075, 1.014, -3.3), (0.1, 1.001, -4.9), (0.125, 0.974, -4.9),
                (0.15, 0.97, -10.8), (0.175, 0.885, -7.3), (0.2, 0.894, -9.8), (0.225, 0.957, -7.1), (0.25, 0.985, -3.4), (0.275, 0.982, -5.5),
                (0.3, 0.974, -15), (0.325, 0.986, -14.4), (0.35, 0.99, -7), (0.375, 1.014, -3.2), (0.4, 1.014, -1.1), (0.425, 1.011, 0),
                (0.45, 1.003, -2.8), (0.475, 0.982, -4.1), (0.5, 0.97, -5.4), (0.525, 0.941, -5.6), (0.55, 0.948, -5.6), (0.575, 0.974, -2.9),
                (0.6, 0.982, -2), (0.625, 0.992, -3.5), (0.675, 0.996, -2.2), (0.725, 0.998, -4.5), (0.825, 0.986, -0.4), (0.925, 0.982, -2.8),
                (1.025, 0.975, 0), (1.075, 0.972, -1.8), (1.1, 0.967, -6.4), (1.125, 0.932, -8), (1.15, 0.943, -4.6), (1.175, 0.938, -5.5),
                (1.2, 0.933, -13.6), (1.225, 0.828, -11.5), (1.275, 0.808, -19.6), (1.325, 0.82, -25.3), (1.35, 0.824, -31.6), (1.38, 0.82, -45))


def owl_tawny(rng, f0=940.0):
    """A male tawny owl's hoot, 'hoooo ... hu, hu-hu-hu-hooooo', following the pitch and level measured on a field recording (tables
    above): the long note, a pause of about 3 s, a soft short note 20 dB down, then the quavering part 0.75 s after it. Nearly a pure
    tone: on the recording the 3rd harmonic was 20 to 28 dB down and the 2nd fainter still."""
    def contour(table, stretch):
        ts, ps, gs = (np.array(c, float) for c in zip(*table))
        m = secs(ts[-1] * stretch)
        tt = np.arange(m) / SR / stretch
        f = f0 * np.interp(tt, ts, ps) * (1.0 + 0.003 * unit(d.lp(rng.standard_normal(m + 64), 30.0, 1))[64:])
        a = d.db(np.interp(tt, ts, gs)) * swell(m, 0.01, 0.01)
        return (tone(f, (1.0, 0.01, 0.06)) + narrow(m, rng, f0, 120.0) * 0.05) * a
    stretch = rng.uniform(0.96, 1.04)
    # the soft middle note, as measured: a quick blip near 800 Hz, then a faint 935 Hz note sagging to 840
    short = ((0.0, 0.95, -12), (0.025, 0.86, -2), (0.05, 0.852, 0), (0.075, 0.855, -6), (0.1, 0.99, -9), (0.275, 0.99, -10),
             (0.3, 0.98, -11), (0.35, 0.963, -16), (0.55, 0.89, -16), (0.6, 0.89, -35))
    return seq([(contour(TAWNY_LONG, stretch), 3.08 * stretch), (contour(short, stretch) * d.db(-12.0), 0.175 * stretch),
                (contour(TAWNY_QUAVER, stretch), 0.0)])


def owl_kewick(rng, f0=1115.0):
    """The tawny owl's other call, 'ke-wick'. Measured on a field recording (Commons XC491062, CC BY-SA 4.0): about a quarter of a
    second, a reedy stack of overtones on 1.1 kHz that holds, then jumps up a fifth of its pitch at the very end."""
    m = secs(rng.uniform(0.22, 0.27))
    x = np.linspace(0.0, 1.0, m)
    f = f0 * rng.uniform(0.98, 1.03) * (1.0 + 0.2 * np.clip((x - 0.5) / 0.4, 0.0, 1.0) ** 2)
    return tone(f, (0.5, 1.0, 0.9, 0.6, 0.3, 0.12)) * np.sin(np.pi * x ** 1.6) ** 0.8
NIGHT_AIR = (-14.0, -9.0, -8.0, -9.0, -12.0, -18.0, -26.0, -35.0, -44.0)


def _night_air(rng, n):
    return spread_c(tint(n, rng, NIGHT_AIR) * pwander(n, rng, 0.7, 1.1, 3.0, 8.0), 500.0)


def _owl_bus(rng, n, calls):
    """Owl phrases far off under a long open-air tail. calls: (time 0..1, phrase, pan, gain)."""
    bus = np.zeros((n, 2))
    for when, x, pos, g in calls:
        wput(bus, d.lp(x, 2200.0, 1), int(when * n), pos, g)
    return roomc(bus, 2.2, 0.9, bright=0.25, pre=0.06, seed=int(rng.integers(1 << 30)))


@preset("night_woods", "Owls only", "realistic", "bed", level=-25.0, heard="kept",
        use="A still night outdoors; only owls hooting", loops=True)
def night_woods_horned_owls(rng):
    """No frogs. A low still air, two crickets far away, and two owls: a great horned owl hooting its measured phrase
    every 8 s and a second, higher one (the female is higher, per the species account; how much higher is a guess)
    answering from further off."""
    n = secs(20.0)
    owl = _owl_bus(rng, n, [(0.1, owl_hoot(rng, 310.0), -0.35, 1.0), (0.3, owl_hoot(rng, 368.0), 0.55, 0.45),
                            (0.5, owl_hoot(rng, 310.0), -0.35, 0.95), (0.72, owl_hoot(rng, 368.0), 0.55, 0.4)])
    cricket = R.render("crickets", seed=int(rng.integers(1 << 30)), seconds=20.0, count=2, pace=0.7, rests=0.6)[0]
    return done(owl / np.max(np.abs(owl)) * d.db(-8.0) + _night_air(rng, n) * d.db(-33.0) + pband(cricket, hi=5000.0, order=1) / rms(cricket) * d.db(-36.0))


@preset("night_woods", "Tawny owl wood", "realistic", "bed", level=-25.0, heard="kept",
        use="A night in a European wood; an owl hooting", loops=True)
def night_woods_tawny_owl(rng):
    """A European night: a male tawny owl's hoot (a long note near 950 Hz that sags as it goes, a pause of
    about 3 s, a soft short note, then 'hu, hu, hu-hooooo'), pitch and level followed every 25 to 40 ms from a field
    recording, once in the loop, answered three times from another tree by the sharp 'ke-wick' call (length, 1.1 kHz
    pitch, overtones and end-jump measured on a field recording), with a few crickets and night air. No frogs."""
    n = secs(20.0)
    owl = _owl_bus(rng, n, [(0.15, owl_tawny(rng, 940.0), 0.3, 1.0), (0.5, owl_kewick(rng) * 0.3, -0.5, 1.0), (0.535, owl_kewick(rng) * 0.3, -0.5, 1.0),
                            (0.8, owl_kewick(rng) * 0.25, -0.5, 1.0)])
    crickets = R.render("crickets", seed=int(rng.integers(1 << 30)), seconds=20.0, count=3, pace=0.8, rests=0.4)[0]
    return done(owl / np.max(np.abs(owl)) * d.db(-9.0) + _night_air(rng, n) * d.db(-33.0) + crickets / rms(crickets) * d.db(-30.0))


# ================================================================ office
# Noise criterion curves, octave bands 63 Hz to 8 kHz in dB (the published NC table, as engineeringtoolbox gives it); 14 kHz continued.
NC = {25: (54, 44, 37, 31, 27, 24, 22, 21, 20), 35: (60, 52, 45, 40, 36, 34, 33, 32, 31), 40: (64, 56, 50, 45, 41, 39, 38, 37, 36)}


def air_handling(rng, n, nc, lows=(-16.0, -10.0, -4.0), duct=0.0):
    """Ventilation noise on an NC curve. The lowest bands are taken down (by `lows` dB): played back louder than a real
    room, the full curve is all rumble, which was rejected by ear for room tone. duct rolls the top off, as lined ducts do."""
    levels = np.array(NC[nc], float)
    levels[:len(lows)] += lows
    levels -= duct * np.array((0, 0, 0, 0, 0, 2, 5, 9, 14.0))
    body = tint(n, rng, levels - levels.max())
    return pband(body, hi=700.0, order=1) * pwander(n, rng, 0.9, 1.06, 3.0, 8.0) + pband(tint(n, rng, levels - levels.max()), lo=700.0, order=1) * pwander(n, rng, 0.88, 1.08, 2.0, 7.0)


def machine_tones(rng, n, tones):
    """Fan and mains tones as slightly unsteady narrow bands: (Hz, width Hz, level dB) each, plus a slow beat on the whole."""
    y = sum(narrow(n, rng, f, w) * d.db(g) for f, w, g in tones)
    return y * pwander(n, rng, 0.8, 1.0, 2.0, 6.0)


def keys_burst(rng, seconds, rate, pitch, dist):
    """A run of typing heard across a room: the skill's `typing` recipe at the given thock pitch, now and then ending on
    the enter key, dulled and quieted for its distance."""
    x = R.render("typing", seed=int(rng.integers(1 << 30)), seconds=float(seconds), rate=float(rate), human=0.8, pitch=float(pitch),
                 enter=bool(rng.random() < 0.3))[0]
    return far(d.mono(x), dist, 9000.0, 2800.0)


def phone_bell(rng, seconds=2.0):
    """An old bell telephone: a clapper at about 20 strikes a second on two gongs (partials 521, 732, 934 Hz and their
    multiples, ringing 0.8 s: the telephone bell in Farnell's Designing Sound)."""
    m = secs(seconds + 0.8)
    out = np.zeros(m)
    for i in range(int(seconds * 20.0)):
        base = (521.0, 732.0, 934.0) if i % 2 == 0 else (521.0 * 1.19, 732.0 * 1.19, 934.0 * 1.19)
        fr = [b * k for k in (1.0, 2.76, 5.4) for b in base]
        k = d.modal(fr, [0.8 / (1 + 0.6 * j // 3) for j in range(9)], [1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15], secs(0.8), rng, hardness=0.9)
        at_ = secs(i / 20.0 * rng.uniform(0.995, 1.005))
        out[at_:at_ + len(k)] += k[:m - at_] * rng.uniform(0.8, 1.0)
    return out


def printer_dot_matrix(rng, lines=4):
    """A dot-matrix printer: the head buzzing across each line in bursts (pins firing near 1.1 kHz, broken up by the gaps between
    words), a zip back and a line-feed clunk. Built from a description only: the rates are working values, not measured."""
    out = np.zeros(secs(lines * 1.25 + 0.5))
    t = 0.1
    for _ in range(lines):
        m = secs(rng.uniform(0.6, 0.85))
        gate = (d.lp((rng.random(m // 480 + 1) < 0.78).astype(float).repeat(480)[:m], 300.0, 1))
        pins = d.square(np.full(m, rng.uniform(1050.0, 1150.0)), width=0.2) * (0.6 + 0.4 * np.sign(rng.standard_normal(m // 40 + 1)).repeat(40)[:m])
        head = d.bp(pins * gate + 0.4 * rng.standard_normal(m) * gate, 700.0, 6000.0, 1)
        out[secs(t):secs(t) + m] += head * 0.6
        t += m / SR
        k = secs(0.16)
        zipb = d.bp(rng.standard_normal(k), 400.0, 2500.0, 1) * np.hanning(k) * 0.8 * (1 + 0.5 * d.saw(d.glide(k, 220.0, 90.0)))
        out[secs(t):secs(t) + k] += zipb
        c = secs(0.06)
        out[secs(t + 0.15):secs(t + 0.15) + c] += d.lp(rng.standard_normal(c), 900.0, 2) * np.exp(-np.arange(c) / (0.01 * SR)) * 5.0
        t += 0.3 + rng.uniform(0.0, 0.15)
    return out


def _office(rng, seconds, nc, duct, tones, tone_db, desks, air_db=0.0):
    """Air on an NC curve, machine tones and typists. desks: (distance 0..1, pan, key pitch Hz, keys a second, share of
    the time typing)."""
    n = secs(seconds)
    air = air_handling(rng, n, nc, duct=duct)
    bed = d.stereo(air / rms(air) * d.db(air_db) + machine_tones(rng, n, tones) * d.db(tone_db))     # mono: a steady hush widened turns restless
    ev, send = np.zeros((n, 2)), np.zeros((n, 2))
    for dist, pos, pitch, rate, share in desks:
        t = rng.uniform(0.3, 4.0)
        while t < seconds - 0.5:
            length = min(rng.uniform(0.8, 4.5), seconds - t)
            x = keys_burst(rng, length, rate * rng.uniform(0.8, 1.15), pitch, dist)
            wput(ev, x, secs(t), pos, 1.0)
            wput(send, x, secs(t), pos, 0.3 + dist)
            t += length + rng.exponential(length * (1.0 / share - 1.0)) + 0.6
    return n, bed, ev, send


@preset("office", "1980s office", "retro-tech", "bed", level=-25.0, heard="kept",
        use="An office in the 1980s; clacky keys, dot-matrix printer", loops=True)
def office_1980s(rng):
    """An older room: a loud beige-box fan (tones at 175 and 350 Hz over NC-40 air), a faint 15.7 kHz television-tube
    whine, two deep clacking keyboards (the `typing` recipe at 380 and 340 Hz), a dot-matrix printer buzzing out four
    lines, and a bell telephone ringing once (gong partials 521, 732 and 934 Hz struck 20 times a second, from Farnell)."""
    desks = [(0.2, -0.5, 380.0, 5.5, 0.35), (0.7, 0.5, 340.0, 4.0, 0.3)]
    n, bed, ev, send = _office(rng, 20.0, 40, 0.3, [(175.0, 2.0, 0.0), (350.0, 4.0, -4.0), (525.0, 6.0, -9.0), (120.0, 1.0, -2.0)], -24.0, desks)
    t = np.arange(n) / SR
    bed = bed + d.stereo(np.sin(2 * np.pi * (round(15734.0 * 20.0) / 20.0) * t)) * rms(bed) * d.db(-24.0)
    far_bus = np.zeros((n, 2))
    wput(far_bus, d.lp(printer_dot_matrix(rng), 5000.0, 1), int(0.08 * n), -0.7, 0.2)
    wput(far_bus, d.lp(phone_bell(rng), 4500.0, 1), int(0.58 * n), 0.6, 0.25)
    keys = ev + (roomc(send, 0.5, 0.5, bright=0.5, pre=0.012, seed=34) - send)
    far_bus = roomc(far_bus, 0.6, 0.5, bright=0.4, pre=0.02, seed=35)
    k = rms(bed)
    return done(bed * d.db(-9.0) + keys / np.max(np.abs(keys)) * k * d.db(21.0) + far_bus / np.max(np.abs(far_bus)) * k * d.db(18.0))
