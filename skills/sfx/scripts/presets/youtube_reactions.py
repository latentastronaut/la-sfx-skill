"""YouTube edit punctuation, part two: subtle shimmers, a coin 'ching', stabbing strings, and wordless 'no', 'wow', 'ooh'
and 'aah'.

The crowds and choirs are synthesis only, with no recorded voices in them: they are offered as what they are.

In the notes on how each is made, [S] marks a value a published source states, [M] one measured from a reference
recording (used as a reference only, no samples taken), [K] something remembered and not checked, and [I] a guess or a
starting value.

The helpers at the top are the building blocks sfx_dsp lacks: a resonator, a Klatt cascade and a sung-formant bank for
vowels, a glottal pulse, a bowed-string section, a brass voice, a stiff-string piano tone and a chip volume stepper.
The 8-bit takes here are drawn directly with these and sfx_dsp, not with sfx_chip, and keep the samples they were kept
with.
"""
import numpy as np
from scipy import signal

import sfx_dsp as d
from sfx_dsp import SR, secs
from sfx_presets import preset, sound

sound("subtle_shimmer", "Subtle shimmer")
sound("money_ching", "Money ching")
sound("psycho_stab", "Psycho stab")
sound("say_no", "A 'no' sound")
sound("say_wow", "A 'wow' sound")
sound("oohs_aahs", "Oohs and aahs")

TAU = 2.0 * np.pi


def put(buf, x, at, pos=0.0, gain=1.0):
    """Add one event into a stereo buffer at a time in seconds; a mono event is panned to pos."""
    i = int(round(max(at, 0.0) * SR))
    seg = (d.pan(x, pos) if x.ndim == 1 else x) * gain
    seg = seg[:max(0, len(buf) - i)]
    buf[i:i + len(seg)] += seg


def unit(x):
    """Peak at 1, so layer gains mean what they say."""
    return x / (np.max(np.abs(x)) + 1e-12)


def rms1(x):
    return x / (np.sqrt(np.mean(x * x)) + 1e-12)


def res(x, f, bw):
    """One resonance: a peak filter with unity gain at f and a bandwidth in Hz (a formant, a body mode)."""
    b, a = signal.iirpeak(min(f, SR * 0.45), max(f / bw, 0.3), fs=SR)
    return signal.lfilter(b, a, x, axis=0)


def klatt(x, freqs, bws):
    """Klatt's cascade of formant resonators (unity gain at 0 Hz each), so vowel peak levels come out by themselves."""
    for f, bw in zip(freqs, bws):
        c = -np.exp(-TAU * bw / SR)
        b = 2.0 * np.exp(-np.pi * bw / SR) * np.cos(TAU * f / SR)
        x = signal.lfilter([1.0 - b - c], [1.0, -b, -c], x)
    return x


def glottal(f0, rng, oq=0.65, breath=0.05, tilt=2500.0):
    """Voice source: Rosenberg-B flow pulse (3t^2 - 2t^3 opening, parabolic closing), differentiated for lip radiation,
    plus breath noise that follows the open phase. f0 is per sample. Made at twice the rate: the closing edge aliases."""
    f = np.repeat(np.asarray(f0, dtype=float), 2)
    p = (np.cumsum(f) / (2 * SR) + rng.random()) % 1.0
    tp, tn = oq * 0.7, oq * 0.3
    a = np.clip(p / tp, 0.0, 1.0)
    flow = np.where(p < tp, 3 * a * a - 2 * a ** 3, np.where(p < oq, 1.0 - ((p - tp) / tn) ** 2, 0.0))
    dflow = np.diff(flow, prepend=flow[0]) * (2 * SR / np.maximum(f, 1.0)) * (tn / 2.0)
    y = signal.resample_poly(dflow, 1, 2)[:len(f0)]
    fl = signal.resample_poly(flow, 1, 2)[:len(f0)]
    if tilt:
        y = d.lp(y, tilt, 1)                                   # a relaxed voice has less top than a pressed one
    return y + d.hp(rng.standard_normal(len(y)), 1500.0, 1) * (0.25 + fl) * breath


# Exclaimed vowels, measured on single recorded voices [M]: an 'oh' (F1 424 to 520, F2 916 to 1176, then 2450, 3380,
# 4060 Hz) and two 'ah's (F1 630 to 760, F2 1050 to 1340, F3 2750 to 2970, 3600). Peterson and Barney's read-speech
# averages [S] are 300/870/2240 for 'oo' and 730/1090/2440 for 'ah': a crowd's 'ooh' is more open than a read 'oo'.
# Bandwidths are remembered [K].
SPOKEN = {"oo": (430.0, 920.0, 2450.0, 3400.0, 4100.0), "ah": (730.0, 1200.0, 2850.0, 3600.0, 4500.0)}
SPOKEN_BW = (60.0, 90.0, 150.0, 200.0, 200.0)
# Sung vowels: Csound manual appendix D [S]: formant Hz, level dB, bandwidth Hz.
SUNG = {
    ("soprano", "a"): ((800, 1150, 2900, 3900, 4950), (0, -6, -32, -20, -50), (80, 90, 120, 130, 140)),
    ("soprano", "u"): ((325, 700, 2700, 3800, 4950), (0, -16, -35, -40, -60), (50, 60, 170, 180, 200)),
    ("alto", "a"): ((800, 1150, 2800, 3500, 4950), (0, -4, -20, -36, -60), (80, 90, 120, 130, 140)),
    ("alto", "u"): ((325, 700, 2530, 3500, 4950), (0, -12, -30, -40, -64), (50, 60, 170, 180, 200)),
    ("tenor", "a"): ((650, 1080, 2650, 2900, 3250), (0, -6, -7, -8, -22), (80, 90, 120, 130, 140)),
    ("tenor", "u"): ((350, 600, 2700, 2900, 3300), (0, -20, -17, -14, -26), (40, 60, 100, 120, 120)),
    ("bass", "a"): ((600, 1040, 2250, 2450, 2750), (0, -7, -9, -9, -20), (60, 70, 110, 120, 130)),
    ("bass", "u"): ((350, 600, 2400, 2675, 2950), (0, -20, -32, -28, -36), (40, 80, 100, 120, 120)),
}


def sung(src, part, vowel, f0_top):
    """Parallel formants at the table's levels. The source falls about 6 dB per octave, so each formant is raised by
    its distance from F1 to land on the table's level; signs alternate so neighbours do not cancel between peaks."""
    fr, am, bw = SUNG[(part, vowel)]
    y = np.zeros(len(src))
    for i, (f, a, b) in enumerate(zip(fr, am, bw)):
        f = max(float(f), f0_top * 1.03) if i == 0 else float(f)   # a vowel vanishes when the pitch passes F1
        y += (-1.0) ** i * d.db(a) * (f / fr[0]) * res(src, f, b)
    return y


def smooth(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def edges(n, attack, release):
    """Raised-cosine in and out."""
    e = np.ones(n)
    a, r = min(secs(attack), n // 2), min(secs(release), n // 2)
    e[:a] = 0.5 - 0.5 * np.cos(np.pi * np.arange(a) / a)
    e[n - r:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(r) / r)
    return e


def crowd(rng, voices, seconds, contour, vowel, morph_u=None, h=0.0, ragged=0.25, kids=0.15, spread=0.8, excite=1.0, air=0.1):
    """A small crowd exclaiming one vowel: each voice has its own pitch, size, start, length, breath and place.

    contour is [(position 0..1, semitones)]. vowel is "oo" or "ah"; with morph_u every voice goes from "oo" to "ah"
    around that position, at its own moment. h adds a breathy 'h' before the voice. ragged is the spread of the starts
    in seconds: in a recorded fireworks crowd the voices come in over a second or more [M]. Pitches are excited ones:
    that crowd's strongest voices sit near 365 Hz [M]. air is a bed of breath under the voices.
    """
    out = np.zeros((secs(seconds + 3.0 * ragged + 0.9), 2))
    cu, cs = zip(*contour)
    for _ in range(voices):
        r = rng.random()
        if r < kids:
            base, size = rng.uniform(360, 460), 1.35           # formant scale for a child [I]
        elif r < kids + (1 - kids) / 2:
            base, size = rng.uniform(280, 400), 1.17           # women [I]
        else:
            base, size = rng.uniform(150, 230), 1.0
        base *= excite
        size *= rng.uniform(0.92, 1.08)
        n = secs(seconds * rng.uniform(0.55, 1.0))
        t = np.arange(n) / SR
        u = np.linspace(0.0, 1.0, n) ** rng.uniform(0.85, 1.2)
        flutter = sum(np.sin(TAU * (fr * t + rng.random())) for fr in (12.7, 7.1, 4.7)) * 0.07   # Klatt's slow wander
        st = np.interp(u, cu, cs) * rng.uniform(0.6, 1.3) + rng.uniform(-0.3, 0.3) + flutter
        f0 = base * 2.0 ** (st / 12.0)
        src = glottal(f0, rng, rng.uniform(0.55, 0.72), rng.uniform(0.08, 0.2), tilt=4000.0)

        def shape(sig, v):
            fr = [f * size for f in SPOKEN[v]]
            fr[0] = max(fr[0], float(f0.max()) * 1.05)
            fr[1] = max(fr[1] * rng.uniform(0.95, 1.12), fr[0] * 1.3)
            y = klatt(sig, fr, SPOKEN_BW)
            return rms1(y + 1.2 * d.bp(y, 1300.0, 2600.0) + 2.5 * d.bp(y, 2300.0, 3900.0))     # recorded voices keep 1 to 3% of their energy at 2 to 4 kHz [M]

        if morph_u is None:
            y = shape(src, vowel)
        else:
            at = morph_u * n / SR + rng.uniform(-0.09, 0.09)
            m = smooth((t - at) / rng.uniform(0.12, 0.2) + 0.5)
            y = shape(src, "oo") * 0.8 * (1.0 - m) + shape(src, "ah") * m
        y = y * edges(n, rng.uniform(0.06, 0.12), rng.uniform(0.15, 0.4)) * (0.7 + 0.3 * np.interp(u, cu, cs) / max(max(cs), 1e-6))
        start = min(abs(rng.normal(0.0, ragged)), 3.0 * ragged)
        pos, g = rng.uniform(-spread, spread), rng.uniform(0.3, 1.0) ** 1.5   # a few voices stand out of a real crowd
        if h:
            k = secs(0.11)
            puff = shape(rng.standard_normal(k), "ah" if morph_u is None and vowel == "ah" else "oo") * np.hanning(k)
            put(out, puff, start, pos, g * 0.35 * h)
            start += 0.07
        put(out, y, start, pos, g)
    if air:
        level = d.lp(np.abs(out).sum(axis=1), 6.0, 2)
        bed = klatt(rng.standard_normal(len(out)), [f * 1.1 for f in SPOKEN["ah"]], [b * 3 for b in SPOKEN_BW])
        bed = rms1(bed) * level / (level.max() + 1e-12) * np.sqrt(np.mean(out ** 2)) * air * 4.0
        out = out + d.widen(bed, rng, 0.6)
    return d.tilt(d.lp(d.hp(out, 150.0, 2), 7000.0, 2), 2.5, 800.0)   # the recorded crowd has a third of its energy at 1 to 2 kHz [M]


def choir(rng, parts, seconds, vowel="a", morph_at=None, attack=0.35, release=0.6):
    """Sung voices on fixed notes with their own vibrato. parts is [(voice part, Hz, how many)]."""
    out = np.zeros((secs(seconds + 0.3), 2))
    for part, f, count in parts:
        for _ in range(count):
            n = secs(seconds * rng.uniform(0.94, 1.0))
            t = np.arange(n) / SR
            vib = rng.uniform(15, 50) * np.sin(TAU * (rng.uniform(4.5, 6.5) * t + rng.random())) * np.clip((t - 0.15) / 0.35, 0, 1)
            cents = rng.uniform(-18, 18) + vib + 15 * np.sin(TAU * (rng.uniform(0.3, 0.9) * t + rng.random()))
            src = glottal(f * 2.0 ** (cents / 1200.0), rng, rng.uniform(0.55, 0.7), rng.uniform(0.02, 0.05), tilt=None)
            if morph_at is None:
                y = rms1(sung(src, part, vowel, f))
            else:
                m = smooth((t - morph_at - rng.uniform(-0.1, 0.1)) / rng.uniform(0.15, 0.25) + 0.5)
                y = rms1(sung(src, part, "u", f)) * 0.7 * (1.0 - m) + rms1(sung(src, part, "a", f)) * m
            y = y * edges(n, attack * rng.uniform(0.8, 1.3), release)
            put(out, y, rng.uniform(0.0, 0.08), rng.uniform(-0.8, 0.8), rng.uniform(0.6, 1.0))
    return out


def ping(f, t60, attack=0.002, second=0.25):
    """A tiny bar-like ping: a sine and its 2.76x partner 12 dB down [K], which dies sooner."""
    n = secs(t60 * 1.1 + attack)
    y = d.sine(f, n)
    if f * 2.76 < SR * 0.45:
        y = y + second * d.sine(f * 2.76, n) * d.decay(n, t60 * 0.6)
    return y * d.perc(n, attack, t60)


def bar(f, t60, rng, hard=0.6):
    """One chime of a mark tree: the modes of a free bar (1, 2.756, 5.404, 8.933) struck with a mallet, peak 1. (Not
    sfx_bars.bar, which is a plain sum of decaying sines.)"""
    return unit(d.modal([f, f * 2.756, f * 5.404, f * 8.933], [t60, t60 * 0.6, t60 * 0.35, t60 * 0.2], [1.0, 0.5, 0.25, 0.1],
                        secs(t60 * 1.05), rng, hardness=hard))


def violin_body(x, scale=1.0, pont=0.8):
    """Sound on Sound's three body band-passes (300 Hz Q 3.5 level 4, 700 Hz Q 3.5 level 5, 3 kHz Q 2 level max) [S],
    plus some of the raw string above 2.5 kHz for the glassy near-the-bridge colour, plus the string itself: on a recorded
    violin note the fundamental is the strongest partial and the next two sit 6 to 10 dB under it [M], which the three
    band-passes alone turn upside down for high notes. scale < 1 is a bigger instrument."""
    y = (0.4 * res(x, 300 * scale, 300 * scale / 3.5) + 0.5 * res(x, 700 * scale, 700 * scale / 3.5)
         + res(x, 3000 * scale, 3000 * scale / 2.0) + pont * d.hp(x, 2500 * scale, 1) + 0.9 * x)
    return d.lp(y, 9000.0 * max(scale, 0.55), 1)


def stab(freqs, seconds, rng, players=3, slide=130.0, slide_time=0.04, attack=0.03, release=0.12, detune=12.0,
         noise=0.22, bite=2.0, body=1.0, drive=2.2):
    """One down-bow by a string section. A bowed string's force on the bridge is close to a sawtooth [S], so each
    player is a saw with a slide up into the note, a pitch wobble, a hard front and bow hiss that flutters. The hiss
    starts at once and the pitch takes about 30 ms to speak; the note rings out over about 120 ms and does not stop dead
    (short notes on a recorded violin rise in 60 to 90 ms and dip only 10 to 20 dB between notes [M])."""
    n = secs(seconds)
    t = np.arange(n) / SR
    x, air = np.zeros(n + secs(0.02)), np.zeros(n + secs(0.02))
    for f in freqs:
        for _ in range(players):
            off = int(rng.uniform(0.0, 0.012) * SR)
            wob = d.lp(rng.standard_normal(n), 14.0, 1)
            cents = (rng.uniform(-detune, detune) - slide * rng.uniform(0.7, 1.3) * np.exp(-t * 3.0 / slide_time)
                     + 9.0 * wob / (np.max(np.abs(wob)) + 1e-9))
            env = edges(n, attack, release) * (1.0 + (bite - 1.0) * np.exp(-t / 0.03)) * np.exp(-t / (seconds * 2.5))
            g = rng.uniform(0.7, 1.0)
            x[off:off + n] += d.saw(f * 2.0 ** (cents / 1200.0), phase=rng.random()) * env * g
            am = d.lp(rng.standard_normal(n), 16.0, 1)
            hiss = d.bp(rng.standard_normal(n), 3000.0 * max(body, 0.5), 8000.0)
            env_n = edges(n, 0.004, release) * (1.0 + 3.0 * np.exp(-t / 0.02)) * np.exp(-t / (seconds * 2.5))
            air[off:off + n] += hiss * (0.6 + 0.4 * am / (np.max(np.abs(am)) + 1e-9)) * env_n * g
    y = unit(violin_body(x, body)) + noise * unit(air) * 0.5
    return d.hp(d.saturate(unit(y) * 0.9, drive), max(55.0, min(freqs) * 0.7), 4)   # clipping a cluster makes rumble under it


def brass(f, env, rng, lo=400.0, hi=3500.0, wah=None, wah_mix=0.85, unison=0.0, thin=None):
    """A brass-like voice: a saw whose low-pass opens with loudness (brass gets brighter as it gets louder).
    wah is a per-sample centre frequency for a band-pass: the hand or plunger over the bell. thin is a high-pass in Hz:
    a mute takes most of the fundamental away."""
    n = len(env)
    f = np.full(n, float(f)) if np.isscalar(f) else np.asarray(f, dtype=float)
    s = d.saw(f, phase=rng.random())
    if unison:
        s = 0.5 * (s + d.saw(f * (1.0 + unison), phase=rng.random()))
    y = d.sweep(s, "lp", lo + (hi - lo) * env ** 1.5, q=0.9, block=64)
    if wah is not None:
        y = wah_mix * 2.0 * d.sweep(y, "bp", wah, q=1.6, block=64) + (1.0 - wah_mix) * y
    if thin:
        y = d.hp(y, thin, 4)
    return (y + 0.03 * d.bp(rng.standard_normal(n), 1500.0, 6000.0)) * env


def piano(f, seconds, rng, bright=1.0):
    """A struck stiff string: partials pushed sharp by stiffness, two strings a hair apart, highs dying first."""
    n = secs(seconds)
    t = np.arange(n) / SR
    y = np.zeros(n)
    for k in range(1, 40):
        fk = k * f * np.sqrt(1.0 + 0.0004 * k * k)
        if fk > 10000.0:
            break
        a = abs(np.sin(np.pi * k / 8.3)) / k ** (1.2 / bright)     # the hammer strikes about an eighth of the way along
        e = np.exp(-6.908 * t * (1.0 + 0.3 * k) / 4.0)
        for det in (-0.0003, 0.0004):
            y += a * e * np.sin(TAU * (fk * (1.0 + det) * t + rng.random()))
    y[:secs(0.003)] *= np.linspace(0.0, 1.0, secs(0.003))
    m = secs(0.02)
    y[:m] += 0.4 * d.lp(rng.standard_normal(m + 128), 700.0, 2)[128:] * d.perc(m, 0.001, 0.02)
    return unit(y)


def pulse(f, n=None, width=0.5):
    """A chip's pulse wave with its average removed: a 25% pulse is lopsided, and the offset thumps at every note."""
    return d.square(f, n, width=width) - (2.0 * width - 1.0)


def chip_steps(env, levels=15, rate=60.0):
    """A chip's volume register: 4 bits, changed once per video frame."""
    hop = int(SR / rate)
    stepped = np.round(env[(np.arange(len(env)) // hop) * hop] * levels) / levels
    k = secs(0.001)
    return np.convolve(stepped, np.ones(k) / k, mode="same")      # a 1 ms ramp per step: bare steps tick at 60 Hz


def bell(f0, t60, rng, ratios=(1.0, 2.0, 2.76, 4.07, 5.4, 6.8), amps=(1.0, 0.6, 0.5, 0.3, 0.2, 0.1), hard=0.92):
    """A small struck bell; the default partials are a small bell's [K]."""
    y = d.modal([f0 * r for r in ratios], [t60 / (1.0 + 0.35 * i) for i in range(len(ratios))], amps, secs(t60 * 1.05), rng, hardness=hard)
    return unit(d.hp(y, f0 * 0.4, 2))                          # the partials start mid-cycle, which would thump


C7, D7, E7, G7, A7, C8 = 2093.0, 2349.3, 2637.0, 3136.0, 3520.0, 4186.0


def cascade_gain(f, formants, bws):
    """Level of Klatt's cascade of formant resonators (unity at 0 Hz) at the frequencies f. formants and bws are
    (count, len(f)) so the vowel can move. Used to set each harmonic of a voice made only of sines."""
    g = np.ones_like(f)
    for F, B in zip(formants, bws):
        g = g * F * F / np.sqrt((F * F - f * f) ** 2 + (B * f) ** 2)
    return g


def sine_voice(f0, formants, bws, rng, top=5500.0, hop=240):
    """A voice made only of sines: every harmonic of the per-sample pitch f0 at the level the formant cascade gives it,
    over a source falling 6 dB per octave. No pulse and no breath noise. Levels are worked out every hop samples."""
    n = len(f0)
    grid = np.arange(0, n, hop)
    ph = np.cumsum(f0) / SR
    y = np.zeros(n)
    for k in range(1, int(top / f0.min()) + 1):
        fk = k * f0[grid]
        a = cascade_gain(fk, formants[:, grid], bws[:, grid]) / k * np.clip((top - fk) / 500.0, 0.0, 1.0)   # fade, not cut, at the top
        if a.max() > 1e-5:
            y += np.interp(np.arange(n), grid, a) * np.sin(TAU * (k * ph + rng.random()))
    return y


# ================================================================ subtle_shimmer
@preset("subtle_shimmer", "Ping cloud", "youtube", "accent", level=-28.0, heard="kept", use="A faint glint on text or an object; shortest")
def subtle_shimmer_ping_cloud(rng):
    """Six pings on a pentatonic set C7 to C8, no note twice, onsets inside 150 ms and denser early; each a sine plus a
    2.76x partner 12 dB down [K], 2 ms attack, ring 60 to 250 ms; high-passed at 2 kHz, a 0.4 s room at 15% [I]. The
    `sparkle` recipe at its defaults is about 26 pings over 1.2 s with a 0.9 s room at -23 LUFS; this is a quarter of the
    pings in an eighth of the time, 5 dB lower: a faint glint you nearly miss."""
    out = np.zeros((secs(0.7), 2))
    notes = rng.choice([C7, D7, E7, G7, A7, C8], 6, replace=False)
    for f, at in zip(notes, np.sort(rng.beta(1.0, 2.5, 6)) * 0.15):
        put(out, ping(f * rng.uniform(0.996, 1.004), rng.uniform(0.06, 0.25)), at, rng.uniform(-0.6, 0.6), rng.uniform(0.3, 1.0))
    return d.finish(d.reverb(d.hp(out, 2000.0, 2), t60=0.4, mix=0.15, bright=0.8), fade_out=0.05)


@preset("subtle_shimmer", "Bar chimes, downward", "fantasy", "accent", level=-28.0, heard="kept",
        use="A soft sparkle as something appears; gentle trickle")
def subtle_shimmer_bar_chimes(rng):
    """A mark tree played gently: twelve bars in pitch order from 5.2 kHz down to 2.3 kHz, 28 to 45 ms apart, each with
    the modes of a free bar (1, 2.76, 5.40, 8.93), a soft strike, 1.2 to 2 s of ring (a recorded chime sweep rings 4 to
    5 s at these pitches [M]; shorter here to stay subtle), and a faint second touch as each bar swings into its
    neighbour [K]. The instrument is sourced (bars in pitch order, swept, no definite pitches) [S]; bar count, pitches
    and sweep time are not in any source [I]. About half a second of sweep and under two seconds of ring."""
    out = np.zeros((secs(3.6), 2))
    k, at, prev = 12, 0.0, None
    for i in range(k):
        f = 5200.0 * (2300.0 / 5200.0) ** (i / (k - 1)) * rng.uniform(0.985, 1.015)
        b = bar(f, rng.uniform(1.2, 2.0), rng, hard=0.55)
        g = (0.45 + 0.55 * np.sin(np.pi * (i + 0.5) / k)) * rng.uniform(0.7, 1.0)
        pos = -0.5 + i / (k - 1)
        put(out, b, at, pos, g)
        if prev is not None:
            put(out, prev, at + 0.015, pos - 0.08, g * 0.2)
        prev = b
        at += rng.uniform(0.028, 0.045)
    return d.finish(d.reverb(d.hp(out, 1800.0, 2), t60=0.8, mix=0.15, bright=0.8), fade_out=0.2, tail_db=-50.0)


@preset("subtle_shimmer", "Reverse swell", "cinematic", "transition", level=-28.0, heard="kept", use="Swelling into a reveal or a cut; rises in")
def subtle_shimmer_reverse_breath(rng):
    """Four tiny pings (E7, A7, C8, E8) played into a 0.9 s bright room [K]; only the room is kept: its first half second
    reversed, so it swells into the sync point, then the same room forward, dropping 8 dB in the first 40 ms.
    High-passed at 3 kHz. Half a second of breath rising to a soft glint, then a short fall. The sync mark is the end of
    the swell (0.5 s)."""
    src = np.zeros(secs(0.25))
    for f, g in ((E7, 1.0), (A7, 0.8), (C8, 0.7), (E7 * 2, 0.5)):
        p = ping(f, 0.08)
        src[:len(p)] += p * g
    wet = d.convolve(src, d.reverb_ir(0.9, bright=0.9, seed=3))
    lead = secs(0.5)
    level = d.lp(np.abs(wet).sum(axis=1), 60.0, 2)
    body = wet[int(np.argmax(level)):]                        # start at the room's loudest point, so the swell peaks on the mark
    swell = d.fade(body[:lead][::-1], 0.15, 0.0)
    after = body[:secs(0.7)]
    after = after * np.minimum(1.0, d.db(-8.0) + (1.0 - d.db(-8.0)) * np.exp(-np.arange(len(after)) / (0.02 * SR)))[:, None]
    x = np.concatenate([swell, after])                        # both halves meet at the same sample of the room: no step
    return d.finish(d.hp(x, 3000.0, 2), fade_in=0.05, fade_out=0.2, tail_db=-50.0), {"hit": 0.5}


# ================================================================ money_ching
@preset("money_ching", "8-bit coin blip", "8-bit", "feedback", level=-22.0, heard="kept", use="Buying or collecting something in a retro game")
def money_ching_8bit(rng):
    """12 ms of chip noise for the 'ka', then one square channel: G6 (1568 Hz) for 40 ms and C7 (2093 Hz) for 450 ms
    with a 4-bit stepped decay [I]. The `retro` recipe's coin is the same idea a minor sixth lower (988 to 1319 Hz),
    without the noise tick: a shop's 'bought it' blip."""
    k, a, b = secs(0.012), secs(0.04), secs(0.45)
    held = np.repeat(rng.choice([-1.0, 1.0], k // 6 + 1), 6)[:k]          # chip noise is a held random bit
    x = np.concatenate([held * 0.6, np.zeros(secs(0.02)), d.square(1568.0, a), d.square(2093.0, b) * chip_steps(d.decay(b, 0.5))])
    return d.finish(x * 0.5, fade_out=0.003)


# ================================================================ psycho_stab
EB7, E6, F5, GB4 = 2489.0, 1318.5, 698.5, 370.0


@preset("psycho_stab", "Run of eight stabs", "horror", "accent", level=-19.0, heard="kept",
        use="A stabbing scene or frantic panic; builds over two seconds")
def psycho_stab_run(rng):
    """In the style of the shower-scene cue. Eight down-bows 240 ms apart; the parts enter in turn from the top, every
    two stabs, building the cluster E-flat, E, F, G-flat [S] spread downward by sevenths (E-flat 7, E6, F5, G-flat 4:
    octave placement remembered [K]). Each stab is a section of saws [S: bridge force is near a sawtooth] sliding up
    about 130 cents in 40 ms (the 'slashing' glissando [S]) through the three Sound on Sound body band-passes [S], with
    bow hiss at 3 to 8 kHz and soft clipping. Unmuted and dry, as the scene is [S]; the tempo (about four a second) is a
    guess [I]. The tone balance, the 30 ms the pitch takes to speak and the 120 ms ring-out are set from a recorded solo
    violin playing short notes [M], which is a different way of playing. 'Eek, eek, eek', getting thicker and lower."""
    out = np.zeros((secs(2.6), 2))
    notes = [EB7, E6, F5, GB4]
    for i in range(8):
        put(out, stab(notes[:min(4, 1 + i // 2)], 0.21, rng), i * 0.24, 0.0, 0.9 + 0.1 * (i % 2 == 0))
    return d.finish(d.reverb(out, t60=0.5, mix=0.08, bright=0.6), fade_out=0.05, tail_db=-50.0)


@preset("psycho_stab", "Single stab", "youtube", "accent", level=-19.0, heard="kept", use="A shocking reveal or sudden scare on one cut")
def psycho_stab_single(rng):
    """One down-bow, 280 ms (the file is 0.29 s): five pitches in the high register, four a semitone apart and one an
    octave up (E-flat 6, E6, F6, G-flat 6 and E-flat 7), three players each, 12 cents of spread, the bowed model of
    `psycho_stab_run`. A single grinding shriek. No room."""
    return d.finish(stab([1244.5, 1318.5, 1396.9, 1480.0, EB7], 0.28, rng), fade_out=0.02)


@preset("psycho_stab", "Low heavy strings", "cinematic", "accent", level=-19.0, heard="kept",
        use="Slow dread as something bad sinks in; low and heavy")
def psycho_stab_low_heavy(rng):
    """After the third part of the cue as described: low strings alternating E and F, then dropping to C [S]. Here four
    heavy bows half a second apart, E2+E3, F2+F3, E2+E3, F2+F3, then C2+C3 under an F-sharp (the tritone the cue rests on
    [S]) held for 0.9 s: 'dum, dum, dum, dum, DUUM'. Body resonances moved down for cellos and basses (scale 0.45 [I]),
    a slower attack, a smaller slide, a 1.6 s hall. The lowest octave is below a phone speaker; the upper octave and the
    saw harmonics carry it there. The sync mark is the last bow, 2.0 s in."""
    out = np.zeros((secs(4.6), 2))
    low = dict(players=3, slide=50.0, slide_time=0.06, attack=0.045, release=0.15, body=0.45, bite=1.6, noise=0.15, drive=1.8)
    for i, fs in enumerate(([82.4, 164.8], [87.3, 174.6], [82.4, 164.8], [87.3, 174.6])):
        put(out, stab(fs, 0.38, rng, **low), i * 0.5, 0.0, 0.9)
    put(out, stab([65.4, 130.8, 185.0], 0.9, rng, **{**low, "release": 0.3}), 2.0, 0.0, 1.0)
    return d.finish(d.reverb(out, t60=1.6, mix=0.2, bright=0.4), fade_out=0.3, tail_db=-50.0), {"last": 2.0}


@preset("psycho_stab", "Three comic squeaks", "cartoon", "accent", level=-20.0, heard="kept",
        use="Mock horror over something silly; quick and squeaky")
def psycho_stab_comedic(rng):
    """Three short bows, 110 ms each and 160 ms apart, on a cluster an octave above the single stab (E7, F7, G-flat 7
    with E-flat 7), two players each, with the slide exaggerated to 300 cents so each one squeaks upward: 'eek-eek-eek'
    in half a second. Dry."""
    out = np.zeros((secs(0.7), 2))
    for i in range(3):
        put(out, stab([2637.0, 2793.8, 2960.0, EB7], 0.11, rng, players=2, slide=300.0, slide_time=0.05, release=0.04),
            i * 0.16, 0.0, 1.0)
    return d.finish(out, fade_out=0.02)


@preset("psycho_stab", "8-bit stabs", "8-bit", "accent", level=-21.0, heard="kept", use="A scare or attack in a retro game")
def psycho_stab_8bit(rng):
    """Six stabs of 90 ms, 150 ms apart, on two square channels a semitone apart (E6 on 50% width, F6 on 25%), each
    stepping up to its note in four 8 ms steps from three semitones below, with a 15 ms burst of chip noise as the bow.
    On and off only, no room [I]. Known by its rhythm and the semitone grind; harsh on purpose."""
    out = np.zeros(secs(0.95))
    n, st = secs(0.09), secs(0.008)
    step = np.minimum(np.arange(n) // st, 3)
    k = secs(0.015)
    for i in range(6):
        up = 2.0 ** ((step - 3) / 12.0)
        y = 0.5 * pulse(E6 * up, None, 0.5) + 0.5 * pulse(1396.9 * up, None, 0.25)
        y[:k] += 0.4 * np.repeat(rng.choice([-1.0, 1.0], k // 4 + 1), 4)[:k]
        a = secs(i * 0.15)
        out[a:a + n] += y
    return d.finish(d.hp(out, 200.0, 2) * 0.5, fade_out=0.003)   # the lopsided pulse and the noise burst thump at each stab


@preset("psycho_stab", "Old film stabs", "retro-tech", "accent", level=-19.0, heard="kept",
        use="Quoting the classic movie scare; lo-fi, old-TV sound")
def psycho_stab_old_film(rng):
    """Five stabs of the full four-part cluster (E-flat 7, E6, F5, G-flat 4), 230 ms apart, in mono, band-limited to
    250 Hz to 5.5 kHz and driven hard into soft clipping, over a faint hiss: the bowed model as a 1960 optical track
    might carry it [I]. Narrower and dirtier than the run; the hiss is meant."""
    x = np.zeros(secs(1.5))
    for i in range(5):
        s = stab([EB7, E6, F5, GB4], 0.19, rng)
        a = secs(i * 0.23)
        x[a:a + len(s)] += s
    x = d.saturate(d.bp(x, 250.0, 5500.0, 2) * 1.2, 3.0)
    hiss = d.bp(rng.standard_normal(len(x)), 400.0, 5000.0) * d.db(-42.0)
    return d.finish(d.bp(x + hiss, 250.0, 5500.0, 1)[:secs(1.3)], fade_in=0.01, fade_out=0.05, tail_db=None)


# ================================================================ say_no
@preset("say_no", "Sad trombone, 'womp womp'", "cartoon", "jingle", level=-20.0, heard="kept", use="A fail, a letdown or a joke that bombed")
def say_no_sad_trombone(rng):
    """Fitted to a Wikimedia Commons sad-trombone recording [M]: four notes stepping down by about a semitone (301, 280,
    266, then 257 sagging to 246 and back to 251 Hz), starting at 0, 0.62, 1.10 and 1.70 s, lasting 0.28, 0.26, 0.38 and
    1.35 s, each swelling to its loudest three quarters of the way through. A saw through a low-pass that opens with
    loudness, then a band-pass that rides from about 500 up to 1400 Hz on each swell (870 on the last): the plunger. In
    the recording the fundamental is 19 to 25 dB under the second and third harmonics, hence mostly band-pass and a
    steep 480 Hz high-pass. The four-note 'womp womp' gag, about 3 s."""
    out = np.zeros((secs(3.4), 2))
    for f, at, dur, g, top in ((301.0, 0.0, 0.28, 0.6, 1350.0), (280.0, 0.62, 0.26, 0.6, 1400.0), (266.0, 1.10, 0.38, 0.8, 1100.0)):
        n = secs(dur)
        u = np.linspace(0.0, 1.0, n)
        env = np.where(u < 0.75, (u / 0.75) ** 1.6, 0.5 + 0.5 * np.cos(np.pi * (u - 0.75) / 0.25))
        scoop = 2.0 ** (-30.0 * np.exp(-np.arange(n) / (0.03 * SR)) / 1200.0)
        put(out, brass(f * scoop, env, rng, lo=500.0, hi=3000.0, wah=500.0 + (top - 500.0) * env, thin=480.0), at, 0.0, g)
    n = secs(1.35)
    t = np.arange(n) / SR
    env = np.interp(t, [0.0, 0.4, 1.05, 1.35], [0.0, 1.0, 0.7, 0.0]) ** 1.3
    f = np.interp(t, [0.0, 0.4, 0.6, 1.35], [257.0, 246.0, 251.0, 249.0])
    f = f * 2.0 ** (12.0 * np.clip((t - 0.4) / 0.4, 0, 1) * np.sin(TAU * 5.0 * t) / 1200.0)
    put(out, brass(f, env, rng, lo=500.0, hi=2600.0, wah=450.0 + 420.0 * env, thin=480.0), 1.70, 0.0, 1.0)
    return d.finish(d.reverb(out, t60=0.5, mix=0.08, bright=0.4), fade_out=0.05, tail_db=-50.0)


@preset("say_no", "Piano cluster", "youtube", "accent", level=-20.0, heard="kept", use="Something just went wrong; a sudden awkward moment")
def say_no_piano_cluster(rng):
    """Six notes hit together within 6 ms (C3, D-flat 3, G-flat 3, G3, C4, D-flat 4: semitones and a tritone), each a
    stiff struck string of two detuned strings [I], damped after 0.45 s as a hand coming off the keys: a fist on the low
    middle of a piano."""
    n = secs(0.6)
    x = np.zeros(n + secs(0.01))
    for f in (130.8, 138.6, 185.0, 196.0, 261.6, 277.2):
        a = int(rng.uniform(0.0, 0.006) * SR)
        x[a:a + n] += piano(f, 0.6, rng, bright=1.1) * rng.uniform(0.8, 1.0)
    x[:n] *= edges(n, 0.0005, 0.15)
    return d.finish(d.reverb(x[:n], t60=0.35, mix=0.07, bright=0.5), fade_out=0.03)


# ================================================================ say_wow
@preset("say_wow", "Harp glissando", "fantasy", "accent", level=-20.0, heard="kept", use="Something wonderful appears; a quick dreamy flourish")
def say_wow_harp_gliss(rng):
    """Thirteen plucked strings (Karplus-Strong) rising G4 to C7 on a C pentatonic, as a harp set to a mode and swept
    [S]; gaps closing from 60 to 35 ms with 5 ms of unevenness, each note louder than the last, low strings ringing
    1.5 s and high ones 0.6 s, a 1.2 s room at 25% [I]. A quick upward 'brrring', 0.6 s of run plus the tail. The mark
    is the top note."""
    notes = [392.0, 440.0, 523.3, 587.3, 659.3, 784.0, 880.0, 1046.5, 1174.7, 1318.5, 1568.0, 1760.0, 2093.0]
    out = np.zeros((secs(3.0), 2))
    at = 0.0
    for i, f in enumerate(notes):
        u = i / (len(notes) - 1)
        t60 = 1.5 - 0.9 * u
        s = unit(d.hp(d.pluck(f, secs(t60), rng, t60=t60, bright=0.45 + 0.2 * u), f * 0.6, 2))   # the loop also rings at 0 Hz
        put(out, s, at, -0.5 + u, 0.4 + 0.6 * u)
        top = at
        at += 0.060 - 0.025 * u + rng.uniform(-0.005, 0.005)
    return d.finish(d.reverb(out, t60=1.2, mix=0.25, bright=0.6), fade_out=0.3, tail_db=-50.0), {"top": round(top, 4)}


@preset("say_wow", "Chime sweep up", "cinematic", "transition", level=-21.0, heard="kept", use="A big reveal or a before-and-after; opens out")
def say_wow_bar_chimes_swell(rng):
    """Twenty-six bars in rising order, 2.5 to 8 kHz, 18 to 32 ms apart (0.65 s of sweep), each with free-bar modes.
    Ring times follow a recorded chime sweep [M]: about 3 s at 2.5 kHz falling to 1.3 s at 8 kHz (the recording rings 4
    to 5 s low and 1.7 s high, with about 30 ms between strikes); the rising order is a choice [I]. Under it a C major
    triad of sines played into a room, reversed so it swells to the end of the sweep, then let go into a 1.8 s room: an
    upward shimmer that opens out. The mark is where the sweep tops out."""
    out = np.zeros((secs(5.5), 2))
    k, at = 26, 0.05
    for i in range(k):
        f = 2500.0 * (8000.0 / 2500.0) ** (i / (k - 1)) * rng.uniform(0.985, 1.015)
        put(out, bar(f, 3.2 * (2500.0 / f) ** 0.8 * rng.uniform(0.8, 1.2), rng, hard=0.7), at, -0.7 + 1.4 * i / (k - 1), rng.uniform(0.5, 1.0) * (0.5 + 0.5 * i / k))
        at += rng.uniform(0.018, 0.032)
    n = secs(0.3)
    chord = sum(d.sine(f, n) for f in (523.3, 659.3, 784.0, 1046.5)) * edges(n, 0.05, 0.2)
    wet = d.convolve(chord, d.reverb_ir(1.2, bright=0.5, seed=5))
    lead = secs(at)
    swell = d.fade(wet[secs(0.012):secs(0.012) + lead][::-1], 0.2, 0.0)
    pad = np.concatenate([swell, wet[secs(0.012):] * 0.8])
    put(out, unit(pad), 0.0, 0.0, 0.3)
    return d.finish(d.reverb(out, t60=1.8, mix=0.2, bright=0.8), fade_in=0.03, fade_out=0.4, tail_db=-50.0), {"top": round(at, 4)}


@preset("say_wow", "Magic wand chimes", "fantasy", "accent", level=-21.0, heard="kept", use="Magic happening on screen; long glassy ring")
def say_wow_wand_chimes(rng):
    """Fitted to a recorded 'magic wand' chime shimmer [M]: 36 strikes in 1.1 s on fourteen bars at the measured pitches
    (2256 to 10748 Hz), in no pitch order, the level building for 0.4 s and then thinning; each bar keeps a partial near
    2.7x (measured 2.69 to 2.82) and rings as measured, 4 to 5 s below 5.5 kHz and about 1.7 s at 9 kHz, so the low bars
    hang on for seconds after the strikes stop. About 4 s of glassy ring, long for punctuation: fade it in the edit."""
    out = np.zeros((secs(6.5), 2))
    bars = [2256.0, 2536.0, 2823.0, 3388.0, 3809.0, 4216.0, 4786.0, 5386.0, 6110.0, 6860.0, 7596.0, 8638.0, 9698.0, 10748.0]
    for at in np.sort(rng.beta(1.6, 2.6, 36) * 1.1):
        f = float(rng.choice(bars))
        t60 = float(np.interp(f, [2200.0, 5400.0, 6100.0, 8600.0, 10800.0], [4.5, 4.8, 2.4, 1.7, 1.5]))
        b = unit(d.hp(d.modal([f, f * 2.72], [t60, t60 * 0.5], [1.0, 0.7], secs(t60), rng, hardness=0.8), 1500.0, 2))
        put(out, b, at, rng.uniform(-0.7, 0.7), rng.uniform(0.3, 1.0) * (f / 6000.0) ** 1.2)
        k = secs(0.004)
        put(out, d.hp(rng.standard_normal(k + 64), 3000.0, 2)[64:] * d.decay(k, 0.004), at, 0.0, 0.25)
    return d.finish(d.reverb(out, t60=1.0, mix=0.12, bright=0.9), fade_out=0.4, tail_db=-45.0)


@preset("say_wow", "Brass ta-da", "youtube", "jingle", level=-19.0, heard="kept", use="Proudly presenting a result: ta-da!")
def say_wow_tada(rng):
    """Fitted to a recorded band 'ta-da' [M]: one F-sharp major chord played twice (measured notes 236, 281, 375, 471,
    565 and 753 Hz), a 'ta' that starts within 10 ms and runs straight into the 'da' at 190 ms with no silence between
    (the level only dips by a third), the 'da' then fading almost in a straight line over 1.3 s. The recording has more
    energy at 2 to 4 kHz than at 250 to 500 Hz, so each voice is two saws through a low-pass that opens to 9 kHz with
    loudness, top notes loudest, and the mix is tilted up to meet the measured band shares. A fanfare centres on the
    major triad [S]. 'Ta-DAAA'. The mark is the 'da'."""
    out = np.zeros((secs(2.4), 2))
    chord = ((236.0, 0.5), (281.0, 0.55), (375.0, 0.7), (471.0, 0.8), (565.0, 0.9), (753.0, 1.0))
    n = secs(0.2)
    env = edges(n, 0.006, 0.03) * np.linspace(1.0, 0.7, n)
    for f, g in chord[2:]:
        put(out, brass(f * 2.0 ** (rng.uniform(-6, 6) / 1200.0), env, rng, lo=1200.0, hi=9000.0, unison=0.004), 0.0, rng.uniform(-0.4, 0.4), g)
    n = secs(1.45)
    t = np.arange(n) / SR
    env = edges(n, 0.008, 0.05) * np.interp(t, [0.0, 0.15, 1.4, 1.45], [1.0, 0.9, 0.08, 0.0])
    for f, g in chord:
        vib = 10.0 * np.clip((t - 0.35) / 0.3, 0, 1) * np.sin(TAU * (5.5 * t + rng.random()))
        put(out, brass(f * 2.0 ** ((rng.uniform(-6, 6) + vib) / 1200.0), env, rng, lo=1200.0, hi=9000.0, unison=0.004), 0.19, rng.uniform(-0.5, 0.5), g)
    x = d.tilt(d.reverb(out, t60=0.9, mix=0.15, bright=0.6), 2.0, 700.0)
    return d.finish(x, fade_out=0.1, tail_db=-50.0), {"da": 0.19}


@preset("say_wow", "Sparkle into bell", "anime", "accent", level=-21.0, heard="kept", use="A bright idea or a perfect result lands")
def say_wow_sparkle_bell(rng):
    """Ten pings climbing a pentatonic from 2.1 to 6.3 kHz in 0.35 s, the gaps closing, then a bell on G7 (3136 Hz,
    partials 1, 2.76, 5.4 [K]) ringing 2 s; a 1 s bright room at 20% [I]. 'Tiririring - ding!': the bell is the point,
    the run the lead-in. The mark is the bell."""
    out = np.zeros((secs(3.4), 2))
    notes = [C7, D7, E7, G7, A7, C8, 4698.6, 5274.0, 5587.7, 6272.0]
    at = 0.0
    for i, f in enumerate(notes):
        put(out, ping(f, 0.18), at, rng.uniform(-0.6, 0.6), 0.35 + 0.05 * i)
        at += 0.048 - 0.003 * i
    put(out, bell(G7, 2.0, rng, ratios=(1.0, 2.76, 5.4), amps=(1.0, 0.45, 0.2)), at, 0.0, 1.0)
    return d.finish(d.reverb(out, t60=1.0, mix=0.2, bright=0.9), fade_out=0.3, tail_db=-50.0), {"bell": round(at, 4)}


@preset("say_wow", "Angel choir", "cinematic", "accent", level=-22.0, heard="kept", use="Something heavenly or too good to be true")
def say_wow_angel_choir(rng):
    """Not voices: sixteen glottal-pulse sources (Rosenberg pulse [S]) through the sung-'a' formant tables for bass,
    tenor, alto and soprano from the Csound manual [S], on a C major chord from C3 to E5, each with its own 4.5 to 6.5 Hz
    vibrato, tuning and start; 350 ms attack, 600 ms release, a 2.5 s hall at 35% [I]. The heavenly 'aaah' gag, as a
    synthesizer choir rather than singers."""
    parts = [("bass", 130.8, 2), ("tenor", 196.0, 2), ("tenor", 261.6, 2), ("alto", 329.6, 3), ("alto", 392.0, 2),
             ("soprano", 523.3, 3), ("soprano", 659.3, 2)]
    x = d.lp(d.hp(choir(rng, parts, 1.7, "a"), 120.0, 2), 7000.0, 2)
    return d.finish(d.reverb(x, t60=2.5, mix=0.35, bright=0.5), fade_out=0.4, tail_db=-50.0)


@preset("say_wow", "Two-note chime", "ui", "accent", level=-21.0, heard="kept", use="A small pleasant surprise; short and light")
def say_wow_magic_chime(rng):
    """Two bell notes a fifth apart, B6 then F-sharp 7 (1976 and 2960 Hz), 90 ms apart; partials 1, 2.76, 5.4, 8.9 [K],
    ring 1.6 s, the second a little brighter and louder; a 0.6 s room at 12% [I]. A small, pleased 'di-ding' going up."""
    out = np.zeros((secs(2.0), 2))
    put(out, bell(1975.5, 1.6, rng, ratios=(1.0, 2.76, 5.4, 8.9), amps=(1.0, 0.4, 0.2, 0.08), hard=0.8), 0.0, -0.2, 0.8)
    put(out, bell(2960.0, 1.6, rng, ratios=(1.0, 2.76, 5.4), amps=(1.0, 0.5, 0.25), hard=0.9), 0.09, 0.2, 1.0)
    return d.finish(d.reverb(out, t60=0.6, mix=0.12, bright=0.8), fade_out=0.2, tail_db=-50.0)


@preset("say_wow", "8-bit arpeggio", "8-bit", "jingle", level=-22.0, heard="kept", use="A power-up or achievement in a retro game")
def say_wow_8bit_arp(rng):
    """One square channel running up a C major arpeggio from C5, six notes of 45 ms each, to C7 held 260 ms while its
    width flips between 50% and 25% every 30 ms, over a triangle C4; stepped fade, no room [I]. A game's 'you got it!'
    flourish, half a second."""
    k, hold = secs(0.045), secs(0.26)
    run = [d.square(f, k, width=0.5) for f in (523.3, 659.3, 784.0, 1046.5, 1318.5, 1568.0)]
    w = np.where((np.arange(hold) // secs(0.03)) % 2 == 0, 0.5, 0.25)
    p = (np.arange(hold) * 2093.0 / SR) % 1.0
    last = (np.where(p < w, 1.0, -1.0) - (2.0 * w - 1.0)) * chip_steps(d.line(hold, 1.0, 0.15))
    lead = np.concatenate(run + [last])
    return d.finish((lead * 0.5 + 0.5 * d.triangle(261.6, len(lead)) * (np.arange(len(lead)) < len(lead) - secs(0.05))) * 0.5, fade_out=0.003)


# ================================================================ oohs_aahs
@preset("oohs_aahs", "Synthetic crowd ooh", "youtube", "accent", level=-22.0, heard="kept",
        use="An audience impressed by a trick or a stunt, as a gag; a synthetic stand-in, not real voices")
def oohs_aahs_crowd_ooh(rng):
    """Sixteen synthetic voices, a few of them prominent as in a real crowd: a Rosenberg glottal pulse [S] through a
    Klatt-style cascade of five formants [S]. Fitted to recordings [M]: the vowel is the open 'oh' measured on a recorded
    voice (430, 920, 2450 Hz), F1 pushed up where the pitch passes it; pitches are excited ones (men 150 to 230, women
    280 to 400, children higher), since a recorded fireworks crowd has its strongest voices near 365 Hz with harmonics
    at 730, 1100 and 1460; starts are spread over about half a second, as in that crowd, with voices of unequal length;
    each rises about seven semitones and falls eight; breath noise in every voice and a bed of breath under them. A 1.2 s
    room at 20%. Synthesis only, no recorded voices."""
    x = crowd(rng, 16, 1.4, [(0.0, -3.0), (0.35, 4.0), (1.0, -4.0)], "oo")
    return d.finish(d.reverb(x, t60=1.2, mix=0.2, bright=0.4), fade_out=0.2, tail_db=-50.0)


@preset("oohs_aahs", "Synthetic crowd aah", "youtube", "accent", level=-22.0, heard="kept",
        use="An audience charmed or in awe, as a gag; a synthetic stand-in, not real voices")
def oohs_aahs_crowd_aah(rng):
    """The crowd of `oohs_aahs_crowd_ooh` on 'ah' as measured on two recorded voices (F1 730, F2 1200, F3 2850 Hz [M];
    the read-speech average has F2 at 1090 [S]): 16 voices, each led by a breath of noise through the same formants (an
    'h'), lifting five semitones in the first fifth and then falling ten over 1.6 s, the shape of a recorded 'ahhh,
    pleasantly surprised' [M]. Ragged starts and excited pitches as in the 'ooh'. Synthesis only, no recorded voices."""
    x = crowd(rng, 16, 1.6, [(0.0, -1.0), (0.2, 4.0), (1.0, -6.0)], "ah", h=1.0)
    return d.finish(d.reverb(x, t60=1.2, mix=0.2, bright=0.4), fade_out=0.2, tail_db=-50.0)


@preset("oohs_aahs", "Choir ooh to aah", "fantasy", "accent", level=-22.0, heard="kept", use="A sung 'ooh-aah' of wonder; choir, not crowd")
def oohs_aahs_sung_choir(rng):
    """Twenty-two voices made only of sines, on a C major chord from C3 to E5 (bass, tenor, alto and soprano): each voice
    is every harmonic of its pitch, set to the level a cascade of five formants gives it (Klatt's cascade [S] with the
    Csound sung 'u' and 'a' frequencies and bandwidths [S]) over a source falling 6 dB per octave. No pulse and no
    breath noise: many plain tones together pass as voices better than a noisy voice model does. The formants glide from
    'u' to 'a' over 0.2 to 0.3 s at each voice's own moment near 0.9 s, and all voices glide together in pitch: a
    two-semitone scoop up into the 'ooh', a small lift as it opens and a one-semitone sag at the end [I]. Vibrato 4.5 to
    6 Hz from half a second; a 2 s hall at 25%. One gliding 'oooh-aaah'."""
    seconds = 2.4
    parts = [("bass", 130.8, 3), ("tenor", 196.0, 3), ("tenor", 261.6, 3), ("alto", 329.6, 4), ("alto", 392.0, 3),
             ("soprano", 523.3, 4), ("soprano", 659.3, 2)]
    out = np.zeros((secs(seconds + 0.2), 2))
    for part, note, count in parts:
        fu, _, bu = SUNG[(part, "u")]
        fa, _, ba = SUNG[(part, "a")]
        for _ in range(count):
            n = secs(seconds * rng.uniform(0.94, 1.0))
            t = np.arange(n) / SR
            lag = rng.uniform(-0.05, 0.05)
            glide = np.interp(t - lag, [0.0, 0.35, 0.85, 1.15, seconds], [-2.0, 0.0, 0.0, 0.35, -1.0]) * rng.uniform(0.85, 1.15)
            vib = rng.uniform(10, 30) * np.sin(TAU * (rng.uniform(4.5, 6.0) * t + rng.random())) * np.clip((t - 0.5) / 0.4, 0, 1)
            f0 = note * 2.0 ** ((glide + (rng.uniform(-12, 12) + vib) / 100.0) / 12.0)
            m = smooth((t - 0.9 - rng.uniform(-0.1, 0.1)) / rng.uniform(0.2, 0.3) + 0.5)
            form = np.array([u * (a / u) ** m for u, a in zip(fu, fa)], dtype=float)
            form[0] = np.maximum(form[0], f0 * 1.05)            # a vowel vanishes when the pitch passes F1
            bws = np.array([u + (a - u) * m for u, a in zip(bu, ba)], dtype=float)
            y = rms1(sine_voice(f0, form, bws, rng)) * edges(n, 0.25 * rng.uniform(0.8, 1.3), 0.6)
            put(out, y, rng.uniform(0.0, 0.06), rng.uniform(-0.8, 0.8), rng.uniform(0.6, 1.0))
    x = d.lp(d.hp(out, 120.0, 2), 7000.0, 2)
    return d.finish(d.reverb(x, t60=2.0, mix=0.25, bright=0.5), fade_out=0.4, tail_db=-50.0)
