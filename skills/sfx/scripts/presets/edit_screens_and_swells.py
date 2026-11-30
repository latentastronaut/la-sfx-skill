"""Edit: screens and swells. An old TV changing channel and its static, dial-up modems, ringing ears, boom-whooshes,
suspense drones, reveal swells and reverse cymbals.

Three things were fitted to recordings (used as references only, no samples taken): the modem's stage order and the
length of its line-probing block (a V.34 call), the answer tone's 15 Hz wobble and 450 ms phase flips (an ANSam
recording), and the cymbal's band balance and decay (sampled drum-machine cymbals).

In the notes on how each is made, [S] marks a value a published source states, [M] one measured from a reference
recording, [K] something remembered and not checked, and [I] a guess.
"""
import numpy as np
from scipy import signal

import sfx_dsp as d
import sfx_events  # noqa: F401  (registers explosion, the bang before the ringing)
import sfx_recipes as R
from sfx_dsp import SR, secs
from sfx_presets import preset, sound

sound("tv_static_channel", "TV static, channel change")
sound("modem", "Modem")
sound("ear_ringing", "Ear ringing")
sound("boom_whoosh", "Boom-whoosh")
sound("suspense_drone", "Suspense drone")
sound("reveal_swell", "Reveal swell")
sound("reverse_cymbal", "Reverse cymbal")

TAU = 2.0 * np.pi
LOOP = dict(tail_db=None, fade_in=0, fade_out=0)              # a loop's two ends must stay as built


# ================================================================ helpers
def wrap_reverb(x, t60=3.0, mix=0.3, bright=0.4, seed=0):
    """Reverb for a loop: the tail that runs past the end is folded back onto the start, so the seam has its room too."""
    xs = d.stereo(x)
    n = len(xs)
    wet = d.convolve(xs, d.reverb_ir(t60, bright, 0.012, seed))
    out, rest = wet[:n].copy(), wet[n:]
    while len(rest):
        k = min(n, len(rest))
        out[:k] += rest[:k]
        rest = rest[k:]
    return xs * (1.0 - mix) + out * mix


def periodic_noise(n, rng, lo, hi, tilt_db_oct=0.0):
    """Band-limited noise that repeats exactly every n samples (built in the frequency domain), for seamless loops."""
    f = np.fft.rfftfreq(n, 1.0 / SR)
    mag = 1.0 / np.sqrt(1.0 + (lo / np.maximum(f, 1e-6)) ** 8) / np.sqrt(1.0 + (f / hi) ** 8)
    mag *= (np.maximum(f, 20.0) / 1000.0) ** (tilt_db_oct / 6.0206)
    y = np.fft.irfft(mag * np.exp(1j * rng.uniform(0, TAU, len(f))), n)
    return y / (np.sqrt(np.mean(y * y)) * 3.0)


def narrow_noise(n, rng, f0, width):
    """A wavering near-sine: noise squeezed into a few Hz around f0. Repeats exactly every n samples. A bowed partial."""
    f = np.fft.rfftfreq(n, 1.0 / SR)
    mag = 1.0 / (1.0 + ((f - f0) / (width / 2.0)) ** 2)
    y = np.fft.irfft(mag * np.exp(1j * rng.uniform(0, TAU, len(f))), n)
    return y / np.max(np.abs(y))


def lfsr_noise(n, rate, short=False):
    """The noise channel of an early console: a 15-bit shift register clocked at `rate` Hz. short = the buzzy 93-step mode.

    Not sfx_chip's noise channel: this one is read straight at the output rate, clocked at any rate per sample, and
    emits a bit before it shifts; the 8-bit takes here were kept as this one makes them."""
    rate = np.full(n, float(rate)) if np.isscalar(rate) else np.asarray(rate, dtype=float)
    idx = np.floor(np.cumsum(rate) / SR).astype(int)
    reg, tap, bits = 1, (6 if short else 1), np.empty(idx[-1] + 1)
    for i in range(len(bits)):
        bits[i] = 1.0 if reg & 1 else -1.0
        reg = (reg >> 1) | (((reg ^ (reg >> tap)) & 1) << 14)
    return bits[idx]


def steps(env, levels=16, rate=60.0):
    """Hold an envelope for a video frame at a time and round it to a few volume levels, as a console chip does."""
    hold = np.arange(len(env)) // int(SR / rate) * int(SR / rate)
    return np.round(env[hold] * (levels - 1)) / (levels - 1)


def formants(x, peaks):
    """A fixed vowel-like colour: a few resonant bands in parallel. peaks = [(centre Hz, width Hz, gain)]."""
    return sum(g * d.bp(x, f - w / 2.0, f + w / 2.0, 1) for f, w, g in peaks)


def crackle(n, rng, per_second, lo=1500.0, hi=9000.0):
    """Sparse sharp ticks at random times: static discharge, a dusty contact."""
    hits = (rng.random(n) < per_second / SR) * rng.uniform(0.3, 1.0, n) * rng.choice([-1.0, 1.0], n)
    return d.bp(np.convolve(hits, np.exp(-np.arange(96) / 10.0), mode="same"), lo, hi, 2)


def put(buf, x, at):
    """Add x into buf at `at` seconds (whatever runs past the end is dropped)."""
    i = secs(at) if at > 0 else 0
    k = min(len(x), len(buf) - i)
    if k > 0:
        buf[i:i + k] += x[:k]


def unit(x):
    """Scale to a peak of 1, so two layers can be set against each other in dB."""
    return x / np.max(np.abs(x))


# ================================================================ tv_static_channel
LINE_HZ = 15734.0                                             # NTSC line rate [S]: the whine of a tube set


def tv_snow(n, rng, top=14000.0, flicker=0.2):
    """TV snow: white noise to 14 kHz whose level shivers at 10-30 Hz, so it does not sound like a shaker."""
    am = d.bp(rng.standard_normal(n + SR), 10.0, 30.0, 2)[SR:]
    am = 1.0 + flicker * am / (np.std(am) * 2.0)
    return d.lp(d.noise(n, rng, "white"), top, 4) * am


def tv_click(n, rng, lo=1000.0, hi=3000.0, ms=3.0):
    """The switch itself: a few milliseconds of band-passed impulse."""
    k = secs(ms / 1000.0)
    x = np.zeros(n)
    x[:k] = rng.standard_normal(k) * np.exp(-np.arange(k) / (k / 3.0))
    return d.bp(x, lo, hi, 2)


def tv_change(rng, burst=0.16, cutoff=14000.0):
    """One channel change, mono: thunk and click, a hard-fronted burst of snow, a quick tuning sweep."""
    n = secs(burst + 0.12)
    tt = np.arange(n) / SR
    thunk = np.sin(TAU * 95.0 * tt) * d.perc(n, 0.001, 0.07)
    snow = tv_snow(n, rng, cutoff) * d.perc(n, 0.001, burst * 1.6) * (tt < burst + 0.02)
    m = secs(0.045)
    tune = np.zeros(n)
    tune[secs(burst) - m // 2:secs(burst) + m - m // 2] = d.sweep(d.noise(m, rng, "white"), "bp", d.glide(m, 500, 6000), q=4.0) * np.hanning(m)
    return thunk * 0.5 + tv_click(n, rng) * 5.0 + snow * 3.0 + tune * 2.5


@preset("tv_static_channel", "Channel change", "retro-tech", "transition", level=-20.0, heard="kept", use="Changing channel on an old TV")
def tv_static_channel_change(rng):
    """A 3 ms band-passed click and a 95 Hz thunk, then 160 ms of snow up to 14 kHz with a 1 ms attack and an exponential
    decay, a 45 ms tuning sweep (500 Hz to 6 kHz), then the set settling: 120 Hz hum and the 15,734 Hz line whine fading
    under it. The line rate is sourced [S]; the timings are common practice, not measured [I]. The whine is 40 dB down
    on purpose, and many people cannot hear it."""
    n = secs(0.75)
    tt = np.arange(n) / SR
    x = np.zeros(n)
    put(x, tv_change(rng), 0.0)
    settle = d.fade((np.sin(TAU * 120 * tt) + 0.5 * np.sin(TAU * 60 * tt) + 0.3 * np.sin(TAU * 240 * tt)) * 0.012
                    + np.sin(TAU * LINE_HZ * tt) * 0.012 + tv_snow(n, rng) * 0.05, 0.15, 0.0) * d.decay(n, 1.4)
    return d.finish(d.widen(x + settle, rng, 0.25), fade_out=0.05, tail_db=None)


@preset("tv_static_channel", "Static bed, loop", "retro-tech", "bed", level=-26.0, heard="kept", loops=True,
        use="An old TV on a dead channel, under a scene")
def tv_static_channel_bed_loop(rng):
    """A steady untuned channel: white noise up to 14 kHz with a random 10-30 Hz level shiver of about 20 percent, sparse
    crackle, the 15,734 Hz line whine 40 dB under the hiss and 60/120 Hz hum 45 dB under. A 12 s loop. The `static`
    recipe is band-limited to 9 kHz and has dropouts; this one is TV snow."""
    n = secs(12.5)
    tt = np.arange(n) / SR
    snow = np.stack([tv_snow(n, rng), tv_snow(n, rng)], axis=1) * 0.6 + d.stereo(tv_snow(n, rng)) * 0.6
    x = snow + d.widen(crackle(n, rng, 6.0), rng, 0.5) * 0.6
    x = d.loop(x, 0.5)
    k = len(x)                                                # the tones are added after the crossfade, at loop-exact pitches
    q = lambda f: round(f * k / SR) * SR / k
    tones = np.sin(TAU * q(LINE_HZ) * tt[:k]) * 0.0033 + (np.sin(TAU * q(120) * tt[:k]) + 0.5 * np.sin(TAU * q(60) * tt[:k])) * 0.0019
    return d.finish(x + d.stereo(tones), **LOOP)


@preset("tv_static_channel", "8-bit static", "8-bit", "transition", level=-22.0, heard="kept",
        use="A TV switching channel or glitching in a retro game")
def tv_static_channel_8bit(rng):
    """A console noise channel only, which is all that hardware has for static: one tick of the buzzy short-mode
    register, then long-mode noise at two clock rates with a volume that steps down once per video frame through 16
    levels. No filter, no room."""
    n = secs(0.3)
    tt = np.arange(n) / SR
    rate = np.where(tt < 0.02, 4000.0, np.where(tt < 0.14, 28000.0, 14000.0))
    x = lfsr_noise(n, rate) * steps(np.exp(-tt / 0.11))
    x[:secs(0.02)] = lfsr_noise(secs(0.02), 6000.0, short=True)
    return d.finish(x * 0.5, fade_out=0.002)


# ================================================================ modem
DTMF = {k: (r, c) for r, row in zip((697, 770, 852, 941), ("123", "456", "789", "*0#")) for c, k in zip((1209, 1336, 1477), row)}


def tone(f, seconds, flip_every=None, am_hz=0.0, am_depth=0.0):
    """A line tone. flip_every: seconds between 180 degree phase reversals (the 'snaps' in an answer tone)."""
    n = secs(seconds)
    t = np.arange(n) / SR
    x = np.sin(TAU * f * t)
    if flip_every:
        x = x * np.where(np.floor(t / flip_every) % 2 == 0, 1.0, -1.0)
    return x * (1.0 + am_depth * np.sin(TAU * am_hz * t))


def fsk(bits, mark, space, baud=300):
    """Phase-continuous two-tone data (V.21): a 1 is `mark` Hz, a 0 is `space` Hz."""
    f = np.repeat(np.where(np.asarray(bits) > 0, float(mark), float(space)), SR // baud)
    return np.sin(TAU * np.cumsum(f) / SR)


def dpsk(rng, seconds, fc, baud=600):
    """A carrier whose phase flips or stays with each bit (the 600 bit/s INFO bursts)."""
    sign = np.cumprod(rng.choice([-1.0, 1.0], int(seconds * baud) + 1))
    return np.repeat(sign, SR // baud)[:secs(seconds)] * np.sin(TAU * fc * np.arange(secs(seconds)) / SR)


def probe(rng, seconds):
    """The V.34 line-probing signal: 21 cosines 150 Hz apart from 150 to 3750 Hz, with 900, 1200, 1800 and 2400 Hz left out."""
    t = np.arange(secs(seconds)) / SR
    fs = [f for f in range(150, 3751, 150) if f not in (900, 1200, 1800, 2400)]
    return sum(rng.choice([-1.0, 1.0]) * np.cos(TAU * f * t) for f in fs) / 6.5


def rrc(beta, sps, span=8):
    """Root-raised-cosine pulse: keeps each data symbol inside its share of the band."""
    t = np.arange(-span * sps, span * sps + 1) / sps
    h = np.empty_like(t)
    for i, v in enumerate(t):
        if abs(v) < 1e-9:
            h[i] = 1.0 - beta + 4.0 * beta / np.pi
        elif abs(abs(v) - 1.0 / (4.0 * beta)) < 1e-9:
            h[i] = beta / np.sqrt(2.0) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * beta)) + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
        else:
            h[i] = (np.sin(np.pi * v * (1 - beta)) + 4 * beta * v * np.cos(np.pi * v * (1 + beta))) / (np.pi * v * (1 - (4 * beta * v) ** 2))
    return h / np.sqrt(np.sum(h * h))


def qam(rng, seconds, fc=1800.0, sps=16, grid=4):
    """Scrambled data as a modem sends it: random points of a grid x grid constellation, one per symbol, on a carrier.

    sps = samples per symbol (16 = 3000 symbols/s, 14 = about 3429, 20 = 2400). The result is the band-limited hiss."""
    k = int(seconds * SR / sps) + 1
    pts = np.arange(grid) * 2.0 - (grid - 1)
    sym = rng.choice(pts, k) + 1j * rng.choice(pts, k)
    up = np.zeros(k * sps, dtype=complex)
    up[::sps] = sym
    base = signal.fftconvolve(up, rrc(0.15, sps), mode="same")[:secs(seconds)]
    y = np.real(base * np.exp(1j * TAU * fc * np.arange(len(base)) / SR))
    return y / (np.sqrt(np.mean(y * y)) * 3.0)


def phone_line(x, rng, noise_db=-46.0):
    """The telephone line and the modem's little speaker: 300-3400 Hz, a floor of hiss, a touch of overload."""
    x = x + d.noise(len(x), rng, "pink") * d.db(noise_db) * 3.0
    return d.bp(d.saturate(x, 1.3), 300, 3400, 4)


def handshake(rng, p):
    """The dial-up call as a stage script. p holds each stage's length in seconds; returns (mono, marks)."""
    seq, t = [], 0.0
    marks = {}

    def add(x, gain=1.0, at=None, mark=None):
        nonlocal t
        a = t if at is None else at
        seq.append((np.asarray(x) * gain, a))
        if mark:
            marks[mark] = a
        if at is None:
            t = a + len(x) / SR

    hook = tv_click(secs(0.03), rng, 400, 2500, 6.0) * 4.0
    add(hook, 1.0, mark="off_hook")
    t += 0.04
    if p["dial_tone"]:
        add((tone(350, p["dial_tone"]) + tone(440, p["dial_tone"])) * 0.25, mark="dial_tone")
    marks["dialling"] = t
    for dg in p["digits"]:
        lo, hi = DTMF[dg]
        add((tone(lo, p["dtmf"]) + tone(hi, p["dtmf"])) * 0.3)
        t += p["dtmf"]
    t += p["wait"]
    if p["ring"]:
        add((tone(440, p["ring"]) + tone(480, p["ring"])) * 0.16, mark="ringback")
        add(hook * 0.7)
        t += 0.3
    add(tone(2100, p["ansam"], 0.45, 15.0, 0.2) * 0.42, mark="answer_tone")
    ans_end = t
    cm = np.tile(np.concatenate([np.ones(10), rng.integers(0, 2, 30)]), 20)       # a repeating frame: ten ones, then data
    k = int(p["v8"] * 300)
    add(fsk(cm[:k], 980, 1180) * 0.3, at=max(marks["answer_tone"] + 0.6, ans_end - p["v8"] * 0.6), mark="v8_call_menu")
    t = ans_end + 0.075
    add(fsk(cm[7:7 + int(k * 0.6)], 1650, 1850) * 0.34, mark="v8_joint_menu")
    add(fsk(np.zeros(max(3, int(p["v8"] * 40))), 980, 1180) * 0.3)
    t += 0.075                                                # 75 ms of silence after CJ is in the standard
    marks["probing"] = t
    add(dpsk(rng, p["info"], 2400) * 0.22, at=t)
    add(dpsk(rng, p["info"], 1200) * 0.3)
    add(tone(2400, p["tones"], 0.3) * 0.2, at=t)
    add(tone(1200, p["tones"], 0.45) * 0.36)
    for rep in range(2):                                      # each side probes the line in turn: L1 loud and short, then L2
        add(probe(rng, 0.16) * 0.5)
        add(probe(rng, p["l2"]) * 0.25)
        add(tone(1200 if rep else 2400, 0.2, 0.1) * 0.3)
    t += 0.1
    marks["data"] = t
    a, b = p["train"], p["both"]
    add(qam(rng, a, 1800.0, 16, 2) * d.line(secs(a), 0.7, 1.0)[:, None].ravel() * 1.0)
    t += 0.05
    add(qam(rng, a * 0.9, 1959.0, 14, 4) * 0.95)
    add((qam(rng, b, 1800.0, 16, 8) + qam(rng, b, 1959.0, 14, 8)) * 0.8, mark="both_ways")
    marks["speaker_off"] = t
    out = np.zeros(secs(t + 0.15))
    for x, at in seq:
        put(out, x, at)
    return phone_line(out, rng), marks


@preset("modem", "Full dial-up call", "retro-tech", "foley", level=-20.0, heard="kept",
        use="The internet connecting, 1990s; the whole 19-second call")
def modem_full_handshake(rng):
    """A stage script from the published numbers [S]: 350+440 Hz dial tone, eleven DTMF digits at 70 ms on/off, one
    ringback (440+480 Hz [K]), a 2100 Hz answer tone with a 15 Hz wobble and 180-degree flips every 450 ms, V.21 FSK
    menus (980/1180 then 1650/1850 Hz, 300 baud), 75 ms of silence, 600 bit/s phase-keyed INFO on 1200 and 2400 Hz,
    tones A and B with reversals, the 21-tone probing comb (L1 160 ms loud, L2 quieter), then scrambled data as real QAM
    symbols at 3000 and 3429 symbols a second on 1800 and 1959 Hz carriers, one side, the other, then both, until the
    speaker mutes. 300-3400 Hz throughout. The stage order and the probing block's length were fitted to a recording of a
    V.34 call, and the answer tone's wobble depth (about 0.2) and flip spacing measured from a recording of one [M]; the
    other stage lengths are a guess [I]. It has no 56k 'bong' sweeps, which belong to V.90. A mark at each stage."""
    # 555-0100 to 555-0199 are set aside for fiction, so the number dialled cannot be anyone's real line
    x, marks = handshake(rng, dict(dial_tone=1.1, digits="12125550123", dtmf=0.07, wait=0.5, ring=1.7, ansam=2.7, v8=1.0,
                                   info=0.3, tones=1.2, l2=0.3, train=2.0, both=3.4))
    return d.finish(x, fade_out=0.004, tail_db=None), marks


@preset("modem", "Dial-up, five seconds", "youtube", "accent", level=-20.0, heard="kept",
        use="The internet connecting, 1990s; a quick five-second version")
def modem_short(rng):
    """The same stage script squeezed to five seconds: four fast DTMF digits, 0.95 s of answer tone (two phase snaps),
    half a second of FSK chatter, a short tone and one pair of probing combs, then 1.3 s of data hiss cut dead. No dial
    tone or ringback. A mark at each stage."""
    x, marks = handshake(rng, dict(dial_tone=0.0, digits="5501", dtmf=0.055, wait=0.12, ring=0.0, ansam=0.95, v8=0.55,
                                   info=0.12, tones=0.3, l2=0.14, train=0.35, both=0.65))
    return d.finish(x, fade_out=0.004, tail_db=None), marks


@preset("modem", "Data hiss, loop", "retro-tech", "bed", level=-26.0, heard="kept", loops=True,
        use="Under a 1990s download or hacking scene; steady hiss")
def modem_data_loop(rng):
    """The connected state only: two directions of random 64-point QAM at 3000 and 3429 symbols a second on 1800 and
    1959 Hz carriers, through the 300-3400 Hz line. Real modem data, not band-passed white noise: a dense, grainy hiss
    with a hard band edge. A 10 s loop."""
    s = 10.4
    x = qam(rng, s, 1800.0, 16, 8) + qam(rng, s, 1959.0, 14, 8)
    return d.finish(d.loop(phone_line(x, rng, -50.0), 0.4), **LOOP)


@preset("modem", "Data warble, loop", "retro-tech", "bed", level=-26.0, heard="kept", loops=True,
        use="Old computers sending data, under a scene; warbling tones")
def modem_fsk_chatter_loop(rng):
    """An older, slower modem talking: V.21 two-tone data at 300 baud in both directions (980/1180 Hz and 1650/1850 Hz
    [S]), in bursts of 0.2 to 0.9 s with idle 'mark' tone between, like a terminal session (the burst pattern is a guess
    [I]). It warbles where the data hiss loop hisses. A 12.2 s loop."""
    nb = int(12.5 * 300)

    def stream(p_busy):
        bits, i = np.ones(nb), 0
        while i < nb:
            idle, busy = int(rng.uniform(0.1, 0.7) * 300), int(rng.uniform(0.2, 0.9) * 300)
            if rng.random() < p_busy:
                bits[i + idle:i + idle + busy] = rng.integers(0, 2, len(bits[i + idle:i + idle + busy]))
            i += idle + busy
        return bits

    x = fsk(stream(0.9), 980, 1180) * 0.5 + fsk(stream(0.6), 1650, 1850) * 0.4
    return d.finish(d.loop(phone_line(x, rng, -48.0), 0.3), **LOOP)


@preset("modem", "8-bit dial-up", "8-bit", "accent", level=-22.0, heard="kept", use="Going online in a retro game or chiptune joke")
def modem_8bit(rng):
    """The handshake as an early console would play it: two square channels for the DTMF pairs and the 2100 Hz answer
    tone (its volume flicked each 450 ms where the real tone flips phase), a square FSK warble at 300 baud, then the
    shift-register noise channel for the data. 4 s."""
    seq = []
    for i, dg in enumerate("5501"):
        lo, hi = DTMF[dg]
        m = secs(0.07)
        seq.append(((d.square(float(lo), m) + d.square(float(hi), m, 0.25)) * 0.3, 0.14 * i))
    m = secs(1.1)
    t = np.arange(m) / SR
    seq.append((d.square(2100.0, m, 0.5) * np.where(np.floor(t / 0.45) % 2 == 0, 0.5, 0.3), 0.7))
    bits = rng.integers(0, 2, 180)
    seq.append((d.square(np.repeat(np.where(bits > 0, 980.0, 1180.0), SR // 300), width=0.25) * 0.4, 1.85))
    m = secs(1.5)
    seq.append((lfsr_noise(m, 9000.0) * steps(d.line(m, 0.8, 1.0)) * 0.4, 2.5))
    out = np.zeros(secs(4.0))
    for x, at in seq:
        put(out, x, at)
    return d.finish(out, fade_out=0.002, tail_db=None)


# ================================================================ ear_ringing
def ring_tone(n, freqs, wobble=0.08, rate=0.35, rng=None):
    """Tinnitus tones: sines whose level wavers a little, so it is an ear and not a test tone."""
    t = np.arange(n) / SR
    return sum(np.sin(TAU * f * t + (0.0 if rng is None else rng.uniform(0, TAU))) for f in freqs) / len(freqs) * (1.0 + wobble * np.sin(TAU * rate * t))


def far_scene(n, rng, thuds=6):
    """Something for the muffling to act on: open air and a few far-off thumps and rattles."""
    air = d.noise(n, rng, "pink") * 0.5
    for _ in range(thuds):
        m = secs(0.5)
        hit = d.lp(d.noise(m, rng, "brown"), rng.uniform(150, 2500), 2) * d.perc(m, 0.004, rng.uniform(0.15, 0.4)) * rng.uniform(1.0, 3.0)
        put(air, hit, rng.uniform(0.3, n / SR - 0.6))
    return air


@preset("ear_ringing", "Blast, then ringing", "cinematic", "transition", level=-18.0, heard="kept",
        use="After an explosion, ears ringing; the bang included")
def ear_ringing_blast(rng):
    """The `explosion` recipe as the bang at the start, then the film convention [S]: everything is low-passed (the cutoff
    falls to 550 Hz within 40 ms and reopens over 8 s) while a 3.9 + 5.1 kHz sine pair (the frequencies published for
    Children of Men [S]) holds for 1.5 s and fades exponentially with a slow 0.35 Hz waver. A bed of air and far-off
    thumps is included so the muffling can be heard; in an edit, muffle the scene's own sound the same way instead.
    The fade times are a guess [I]."""
    bang = R.render("explosion", seed=int(rng.integers(1 << 30)), size=0.3, distance=0.05, debris=0.0)[0]
    n = secs(10.5)
    t = np.arange(n) / SR
    bed = d.widen(far_scene(n, rng), rng, 0.4) * 0.05
    prog = bed + d.pad_to(bang, n)[:n] * 1.0
    cut = np.where(t < 0.04, d.glide(n, 14000, 550)[np.minimum((t / 0.04 * n).astype(int), n - 1)], 550.0 * (16000 / 550.0) ** np.clip((t - 1.5) / 8.0, 0, 1) ** 1.5)
    prog = d.sweep(prog, "lp", cut, q=0.707) * (1.0 - 0.6 * np.exp(-np.maximum(t - 0.04, 0) / 3.0) * (t > 0.04))[:, None]
    env = np.clip(t / 0.06, 0, 1) * np.exp(-np.maximum(t - 1.5, 0) / 1.9)
    ring = ring_tone(n, (3900.0, 5100.0)) * env
    out = prog + d.pan(ring, 0.15) * 0.12 + d.pan(ring_tone(n, (3900.0,), 0.05, 0.23) * env, -0.3) * 0.05
    return d.finish(out, fade_out=1.0, tail_db=-55.0)


@preset("ear_ringing", "Ringing, no bang", "cinematic", "bed", level=-22.0, heard="kept",
        use="Dazed after a blast; ringing swells in, then clears")
def ear_ringing_fade_in_out(rng):
    """For laying over a scene after the blast has happened: a 3000 + 3007 Hz beating pair (the lower tone that sits
    under dialogue) swells in over 1.2 s, holds and fades over 6 s, above a low-passed bed (500 Hz, reopening) and a
    66 bpm sub heartbeat at 50 Hz, which is nearly silent on small speakers. The times, the heartbeat and the beat rate
    are a guess [I]."""
    n = secs(9.0)
    t = np.arange(n) / SR
    cut = 500.0 * (14000 / 500.0) ** np.clip((t - 2.5) / 6.0, 0, 1) ** 1.6
    prog = d.sweep(d.widen(far_scene(n, rng, 8), rng, 0.4), "lp", cut) * (0.25 + 0.75 * np.clip(t / 8.0, 0, 1))[:, None] * 0.12
    env = np.clip(t / 1.2, 0, 1) ** 1.5 * np.exp(-np.maximum(t - 3.0, 0) / 1.6)
    beat = np.zeros(n)
    m = secs(0.35)
    for b in np.arange(0.2, 8.0, 60.0 / 66.0):
        for off, g in ((0.0, 1.0), (0.24, 0.6)):
            put(beat, np.sin(TAU * 50 * np.arange(m) / SR) * d.perc(m, 0.01, 0.2) * g * np.exp(-b / 4.0), b + off)
    out = prog + d.stereo(ring_tone(n, (3000.0, 3007.0), 0.06, 0.3) * env) * 0.06 + d.stereo(beat) * 0.25
    return d.finish(out, fade_in=0.3, fade_out=1.0, tail_db=-55.0)


@preset("ear_ringing", "Short gag ring", "youtube", "accent", level=-22.0, heard="kept",
        use="A comic beat after something loud; a quick 'eeee'")
def ear_ringing_short(rng):
    """One 4 kHz sine with a second at 4012 Hz 12 dB under it for a slight shimmer, in at once and gone in 2.2 s, no room
    and no muffled bed: the dry comic version, 1.5-3 s [I]. Piercing by nature, so it is saved quieter than a hit."""
    n = secs(2.2)
    t = np.arange(n) / SR
    x = (np.sin(TAU * 4000 * t) + 0.25 * np.sin(TAU * 4012 * t)) * (1.0 + 0.05 * np.sin(TAU * 0.8 * t))
    return d.finish(x * np.clip(t / 0.03, 0, 1) * np.exp(-np.maximum(t - 0.5, 0) / 0.42), fade_out=0.3, tail_db=-50.0)


@preset("ear_ringing", "Horror bang and ring", "horror", "transition", level=-19.0, heard="kept",
        use="A gunshot or shock in horror, then uneasy ringing")
def ear_ringing_horror(rng):
    """A synthetic crack (a noise burst and a 70-to-35 Hz thump) cut off after 120 ms, 350 ms of near silence (in one of
    the film examples the sound drops out entirely before the ringing [S]), then a 4000/4012 Hz pair with a narrow band
    of noise at 5 kHz (Q about 30) rising over a second and staying for ten, with a muffled low rumble underneath. The
    ring never fully settles, on purpose. Marks: bang, and ring where the ringing begins."""
    n = secs(12.0)
    t = np.arange(n) / SR
    m = secs(0.12)
    bang = np.zeros(n)
    bang[:m] = (d.lp(d.noise(m, rng, "white"), 7000, 2) * d.perc(m, 0.0005, 0.25) * 3.0 + d.sine(d.glide(m, 70, 35)) * 0.9) * d.line(m, 1.0, 0.0, 3.0)
    start = 0.47
    env = np.clip((t - start) / 1.0, 0, 1) ** 2 * np.exp(-np.maximum(t - 4.0, 0) / 2.6)
    ring = ring_tone(n, (4000.0, 4012.0), 0.1, 0.27) + d.bp(d.noise(n, rng, "white"), 4920, 5080, 1) * 1.2
    rumble = d.lp(d.noise(n, rng, "brown"), 120, 2) * np.clip((t - start) / 2.0, 0, 1) * np.exp(-np.maximum(t - 5.0, 0) / 3.0)
    out = d.stereo(bang) + d.pan(ring * env, np.sin(TAU * t / 9.0) * 0.4) * 0.2 + d.widen(rumble, rng, 0.3) * 0.12
    return d.finish(out, fade_out=1.5, tail_db=-55.0), {"bang": 0.0, "ring": start}


# ================================================================ boom_whoosh
def boom(rng, t60=0.9, f0=120.0, f1=40.0, drop=0.2, click=1.0):
    """The editor's bass hit, mono: a sine falling f0 to f1 in `drop` seconds, its octave for small speakers, a low click."""
    n = secs(t60 * 1.2 + 0.1)
    t = np.arange(n) / SR
    f = f1 + (f0 - f1) * np.exp(-t / (drop / 3.0))
    ph = TAU * np.cumsum(f) / SR
    body = (np.sin(ph) + 0.3 * np.sin(2 * ph) * np.exp(-t / (t60 / 5.0))) * d.perc(n, 0.002, t60)
    tick = d.bp(d.noise(n, rng, "white"), 100, 200, 2) * d.perc(n, 0.001, 0.035) * 6.0
    slap = d.bp(d.noise(n, rng, "pink"), 300, 2500, 2) * d.perc(n, 0.001, 0.09)
    return unit(d.hp(d.saturate(body * 0.8, 2.2) + (tick + slap * 1.3) * click, 28, 2))


def air_rise(rng, seconds, lo=300.0, hi=4000.0, q=1.6, curve=2.5):
    """The whoosh half, mono: band-passed noise climbing lo to hi, getting louder all the way, ending at full level."""
    n = secs(seconds)
    x = np.linspace(0, 1, n)
    y = d.sweep(d.noise(n, rng, "pink"), "bp", d.glide(n, lo, hi, 1.3), q=q) + 0.4 * d.sweep(d.noise(n, rng, "pink"), "bp", d.glide(n, lo * 2.5, hi * 2.2, 1.3), q=0.9)
    return unit(y * x ** curve * (1.0 + 0.1 * d.lp(rng.standard_normal(n), 25, 2) * 8.0))


def dark_boom(rng, f0=46.0, t60=2.0, body_t60=1.1, top=1800.0):
    """A boom with no pitch fall, mono (a falling sine is heard as a tom): a steady sub, its steady harmonics for small
    speakers, and a rumble of noise whose top closes from `top` towards 350 Hz as it dies. Weight comes from length."""
    n = secs(t60 * 1.25 + 0.05)
    t = np.arange(n) / SR
    sub = np.sin(TAU * f0 * t) * d.perc(n, 0.008, t60)
    # whole-number harmonics dying faster than the sub: a saturated copy would keep buzzing at full level as the sub fades
    harm = sum(g * np.sin(TAU * k * f0 * t) for k, g in ((2, 0.4), (3, 0.25), (4, 0.12))) * d.perc(n, 0.008, t60 * 0.45)
    cut = top * (350.0 / top) ** np.clip(t / (body_t60 * 0.7), 0, 1)
    rumble = d.sweep(d.hp(d.noise(n, rng, "pink"), 60, 2), "lp", cut, q=0.707) * d.perc(n, 0.006, body_t60)
    rumble = rumble * (1.0 + 0.25 * d.lp(rng.standard_normal(n), 12, 2) * 25)   # an uneven roll, not a steady hiss
    return unit(d.hp(sub + harm + unit(rumble) * 0.7, 28, 2))


@preset("boom_whoosh", "Short and dry", "youtube", "transition", level=-18.0, heard="kept",
        use="A hard cut in a fast edit; short and punchy")
def boom_whoosh_short(rng):
    """A 420 ms noise whoosh (band-pass swept 300 Hz to 4 kHz, easing in) that stops 60 ms before the cut, then the boom
    on the cut: a sine falling 120 to 40 Hz in 200 ms with its octave and a low click, 0.7 s decay, dry. The whoosh peaks
    and stops before the cut and the hit lands on it, as editors advise [S]; the numbers are a guess [I]. The
    `whoosh_hit` compound does the same job with a rumbling slam and no gap; this one is a pitch-dropping 808-style boom.
    The sync point is the boom, 0.48 s in."""
    lead, gap = 0.48, 0.06
    w = air_rise(rng, lead - gap)
    w = d.pan(w, d.line(len(w), -0.7, 0.2)) * 0.8 + d.widen(w, rng, 0.4) * 0.3
    out = d.layer([(d.fade(w, 0.0, 0.004), 0, -3), (boom(rng, 0.7), lead, 0)])
    return d.finish(out, fade_in=0.005, fade_out=0.05), {"hit": lead}


@preset("boom_whoosh", "Long with a hall", "cinematic", "transition", level=-18.0, heard="kept",
        use="A trailer-style scene change or title; big and echoing")
def boom_whoosh_long(rng):
    """A 1.6 s whoosh in three layers (swept noise, a detuned saw growl that bends upward, high air), panned across and
    peaking 60 ms before the cut, ducked 6 dB for 200 ms as the boom lands and then falling away past it. The boom (110 to
    36 Hz, 1.4 s decay) has its own reversed reverb as a 0.5 s pre-swell and a 2.5 s hall after. The layering and the
    ducking follow editors' practice [S]; the numbers are a guess [I]. The sync point is the boom, 1.6 s in."""
    lead, total = 1.6, 2.6
    n = secs(total)
    x = np.linspace(0, 1, n)
    peak = (lead - 0.06) / total
    shape = np.where(x < peak, (x / peak) ** 2.6, np.exp(-(x - peak) * total / 0.22))
    fc = 250.0 * (4500.0 / 250.0) ** np.where(x < peak, (x / peak) ** 1.4, np.exp(-(x - peak) * total / 0.5))
    air = d.sweep(d.noise(n, rng, "pink"), "bp", fc, q=1.4) + 0.5 * d.sweep(d.noise(n, rng, "pink"), "hp", fc * 2.0)
    growl = sum(d.saw(d.glide(n, 55, 110, 1.5) * 2.0 ** (c / 1200.0), phase=rng.random()) for c in (-14, 0, 11)) / 3.0
    growl = d.sweep(d.saturate(growl, 2.5), "bp", fc * 0.6, q=2.5)
    w = unit((air + growl * 0.5) * shape)
    hit_i = secs(lead)
    duck = 1.0 - 0.5 * np.exp(-np.maximum(np.arange(n) - hit_i, 0) / (0.07 * SR)) * (np.arange(n) >= hit_i)
    w = (d.pan(w, np.clip(1.2 * np.tanh(3.0 * (x - peak)), -1, 1)) * 0.8 + d.widen(w, rng, 0.5) * 0.35) * duck[:, None]
    b = boom(rng, 1.4, 110.0, 36.0, 0.28)
    hall = d.reverb(d.lp(b, 1800, 2), t60=2.5, mix=1.0, bright=0.25, pre_delay=0.02, seed=int(rng.integers(1 << 30)))
    pre = d.fade(d.reverse(hall[:secs(0.5)]), 0.2, 0.003)
    out = d.layer([(w, 0, -3), (pre, lead - 0.5, -6), (b, lead, 0), (hall, lead, -8)])
    return d.finish(out, fade_in=0.01, fade_out=0.5, tail_db=-55.0), {"hit": lead}


@preset("boom_whoosh", "Dark steady boom", "cinematic", "transition", level=-18.0, heard="kept",
        use="A heavy, ominous cut or title; long dark rumble")
def boom_whoosh_dark(rng):
    """A 0.9 s air whoosh (band-pass swept 300 Hz to 4 kHz, easing in) that stops one frame (40 ms) before the cut, then
    on the cut a boom with no pitch fall: a steady 44 Hz sine with a 2.2 s decay, its harmonics at 88, 132 and 176 Hz
    dying faster, for small speakers, and a rumble of noise whose top closes from 1.8 kHz towards 350 Hz as it dies, in a
    dark 2.5 s hall. The steady pitch, the soft 8 ms front and the lack of anything above about 2 kHz follow two designed
    booms in the wyzowl sfx-kit (steady at 46-56 Hz, 20 dB down by about 0.4 s) [M]; the decay is longer on purpose, for
    weight. The sync point is the boom, 0.9 s in."""
    lead, gap = 0.9, 0.04
    w = air_rise(rng, lead - gap)
    w = d.pan(w, d.line(len(w), -0.5, 0.3)) * 0.8 + d.widen(w, rng, 0.4) * 0.3
    b = dark_boom(rng, 44.0, 2.2, 1.3)
    hall = d.reverb(d.hp(b, 90, 2), t60=2.5, mix=1.0, bright=0.15, pre_delay=0.02, seed=int(rng.integers(1 << 30)))
    out = d.layer([(d.fade(w, 0.0, 0.006), 0, -8), (b, lead, 0), (hall, lead, -9)])
    return d.finish(out, fade_in=0.005, fade_out=0.5, tail_db=-55.0), {"hit": lead}


# ================================================================ suspense_drone (all loops, built to repeat exactly)
def qf(f, n):
    """The nearest pitch that fits a whole number of cycles into n samples, so a held tone loops with no seam."""
    return round(f * n / SR) * SR / n


@preset("suspense_drone", "Low dissonant cluster", "horror", "bed", level=-25.0, heard="kept", loops=True,
        use="Tension before a reveal; low, dark and dissonant")
def suspense_drone_cluster(rng):
    """Six saws in three detuned pairs on A1 (55 Hz), a minor second above (58.3) and a tritone above (77.8), the pairs
    0.3 to 2 Hz apart so they beat slowly, through a low-pass that breathes between about 150 and 700 Hz over 16 s, in a
    4 s room. Every pitch and the filter cycle fit the 16 s loop exactly. The intervals and rates are a guess [I]. Mostly
    below 700 Hz, so little of it is left on a phone."""
    n = secs(16.0)
    t2 = np.arange(2 * n) / SR
    voices = np.zeros((2 * n, 2))
    for f, det, pos in ((55.0, 0.3125, -0.5), (58.27, 0.8125, 0.5), (77.78, 1.9375, 0.0)):
        for ff, side in ((qf(f, n), -0.35), (qf(f + det, n), 0.35)):
            voices += d.pan(d.saw(ff, 2 * n, phase=rng.random()), np.clip(pos + side, -1, 1))
    cut = 330.0 * 2.0 ** (1.1 * np.sin(TAU * t2 / 16.0 - 1.0))
    y = d.sweep(voices / 6.0, "lp", cut, q=1.3)[n:]           # the second pass: the filter has settled, so the ends meet
    return d.finish(wrap_reverb(d.saturate(y, 1.5), 4.0, 0.3, 0.3, 5), **LOOP)


@preset("suspense_drone", "Endless rise", "cinematic", "bed", level=-25.0, heard="kept", loops=True,
        use="Tension that keeps climbing: a chase, a countdown")
def suspense_drone_shepard(rng):
    """A Shepard tone: nine sines an octave apart, all gliding up one octave every 12 s, each one's level following a
    raised-cosine bell over its place in the nine-octave range (27.5 Hz to 14 kHz, the bell centred near 450 Hz), as in
    the published definition and a SuperCollider recipe (which uses four partials; nine here for smoothness) [S]. A
    second, quieter set sits a tritone above. After 12 s every partial is exactly where the next one started, phase
    included, so the loop is seamless and climbs forever. 12 s an octave is close to the published 10 s [S]."""
    n = secs(12.0)
    u = np.arange(n) / n
    out = np.zeros((n, 2))
    for base, gain, pos in ((27.5, 1.0, -0.25), (27.5 * 2 ** 0.5, 0.4, 0.3)):
        ph0 = rng.uniform(0, TAU)
        for k in range(9):
            f = base * 2.0 ** (k + u)
            ph = ph0 + TAU * np.cumsum(f) / SR
            place = (k + u) / 9.0
            out += d.pan(np.sin(ph) * np.sin(np.pi * place ** 0.85) ** 2 * gain, pos + 0.2 * np.sin(TAU * place))
            ph0 = (ph0 + TAU * np.sum(f) / SR) % TAU              # where this voice ends is where the one above must begin
    return d.finish(wrap_reverb(out / 4.0, 3.5, 0.3, 0.35, 9), **LOOP)


@preset("suspense_drone", "Sub pulse and whine", "horror", "bed", level=-24.0, heard="kept", loops=True,
        use="Horror dread; a slow heartbeat thud under a thin whine")
def suspense_drone_sub_whine(rng):
    """Two halves far apart on purpose: a 42 Hz sine pulsing once a second (60 bpm, 30 ms attack, 0.6 s decay) with its
    octave 12 dB down for small speakers, and far above it two thin sines near 4.2 kHz, 7 Hz apart, with a slow vibrato,
    swelling over the 16 s loop, plus a trace of 2-6 kHz noise 30 dB down. The numbers are a guess [I]. The sub may
    vanish on laptop speakers."""
    n = secs(16.0)
    t = np.arange(n) / SR
    beat = t % 1.0
    env = np.clip(beat / 0.03, 0, 1) * np.exp(-np.maximum(beat - 0.03, 0) / 0.2)
    sub = (np.sin(TAU * 42 * t) + 0.25 * np.sin(TAU * 84 * t)) * env
    vib = 3.0 * np.sin(TAU * t / 4.0)
    swell = 0.3 + 0.7 * (0.5 - 0.5 * np.cos(TAU * t / 16.0)) ** 2
    whine = (np.sin(TAU * 4200 * t + vib) + 0.6 * np.sin(TAU * 4207 * t - vib)) * swell
    air = periodic_noise(n, rng, 2000, 6000) * swell
    x = d.stereo(d.saturate(sub * 0.7, 1.4)) * 0.9 + wrap_reverb(d.pan(whine, 0.3 * np.sin(TAU * t / 8.0)) * 0.03 + d.stereo(air) * 0.03, 5.0, 0.5, 0.6, 3)
    return d.finish(x, **LOOP)


@preset("suspense_drone", "Bowed metal", "horror", "bed", level=-25.0, heard="kept", loops=True,
        use="Something is wrong in a horror scene; eerie singing metal")
def suspense_drone_bowed_metal(rng):
    """Twelve inharmonic partials on a 98 Hz base (free-bar ratios 1, 2.76, 5.4, 8.93 [S] and a second, mistuned set),
    each one a band of noise only 1 to 3 Hz wide so it wavers like a bowed edge, each swelling and dying on its own slow
    cycle, with a faint scrape of high noise, in a 6 s hall. Built in the frequency domain so the 14 s loop repeats
    exactly. No source describes bowed metal: the ratios are a struck bar's, the rest is a guess [I]."""
    n = secs(14.0)
    t = np.arange(n) / SR
    out = np.zeros((n, 2))
    ratios = [1.0, 2.76, 5.40, 8.93, 13.34, 1.52, 3.91, 6.82, 11.2, 2.05, 4.48, 16.1]
    for i, r in enumerate(ratios):
        f = 98.0 * r
        cyc = rng.choice([1, 2, 3])
        swell = (0.5 - 0.5 * np.cos(TAU * cyc * t / 14.0 + rng.uniform(0, TAU))) ** 2
        v = narrow_noise(n, rng, f, 1.0 + 0.002 * f) * swell / (1.0 + i * 0.12) / (1.0 + f / 2500.0)
        out += d.pan(v, rng.uniform(-0.8, 0.8))
    scrape = periodic_noise(n, rng, 5000, 11000) * (0.5 - 0.5 * np.cos(TAU * 2 * t / 14.0 + 1.0)) ** 3
    out = d.saturate(out * 0.5, 1.5) + d.widen(scrape, rng, 0.6) * 0.02
    return d.finish(wrap_reverb(out, 6.0, 0.45, 0.5, 11), **LOOP)


@preset("suspense_drone", "Machine drone", "sci-fi", "bed", level=-25.0, heard="kept", loops=True,
        use="Tension on a spaceship or in a lab; machine hum")
def suspense_drone_fm(rng):
    """Two FM voices a fifth apart (carriers 55 and 82.5 Hz, modulator ratio 1.414, an irrational ratio, so the sidebands
    are inharmonic) whose index sweeps 0.5 to 3 and back over 16 s and 8 s, so the tone clouds over and clears. A 16 s
    loop with a 4 s room."""
    n = secs(16.0)
    t = np.arange(n) / SR
    out = np.zeros((n, 2))
    for fc, period, pos, g in ((55.0, 16.0, -0.4, 1.0), (82.5, 8.0, 0.4, 0.6)):
        fm_hz = qf(fc * 1.414, n)
        idx = 1.75 - 1.25 * np.cos(TAU * t / period + rng.choice([0.0, np.pi]))
        v = np.sin(TAU * fc * t + idx * np.sin(TAU * fm_hz * t)) * (0.8 + 0.2 * np.sin(TAU * t / 4.0 + pos))
        out += d.pan(v * g, pos)
    return d.finish(wrap_reverb(out * 0.5, 4.0, 0.3, 0.3, 21), **LOOP)


# ================================================================ reveal_swell
CHORD = (523.25, 659.26, 783.99, 987.77, 1174.66)             # C major add 9 with the seventh: open, bright, unresolved


def swell_env(n, hit, rise=2.0, t60=3.0, hold=0.0):
    """Up to full level at `hit` seconds, then an exponential fall."""
    t = np.arange(n) / SR
    return np.where(t < hit, np.clip(t / hit, 0, 1) ** rise, np.exp(-6.908 * np.maximum(t - hit - hold, 0) / t60))


@preset("reveal_swell", "Shimmer with sparkles", "fantasy", "transition", level=-20.0, heard="kept",
        use="A magical reveal; a swell that bursts into sparkles")
def reveal_swell_shimmer(rng):
    """A pad of fifteen detuned sine/triangle voices on a C major add-9 chord (C5 E5 G5 B5 D6) swelling over 1.8 s, a
    noise band sweeping 1.5 to 10 kHz with it, a sine gliding up an octave, and on the sync point a spray of about 25 tiny
    pings a second (3-9 kHz, 20-60 ms). After it, the chord an octave and two octaves up blooms late into a 3 s hall,
    which imitates a shimmer reverb. The `reveal` recipe is a chime with an optional air riser; this one has no struck
    note at all. All the numbers are a guess [I]. The sync point is the peak, 1.8 s in."""
    hit, total = 1.8, 5.0
    n = secs(total)
    t = np.arange(n) / SR
    pad = np.zeros((n, 2))
    for f in CHORD:
        for c in (-7, 0, 7):
            ff = f * 2.0 ** ((c + rng.uniform(-2, 2)) / 1200.0)
            pad += d.pan(d.sine(ff, n, rng.random()) + 0.3 * d.triangle(ff, n, rng.random()), rng.uniform(-0.8, 0.8))
    pad = pad / 15.0 * swell_env(n, hit, 2.2, 2.5)[:, None]
    up = np.zeros((n, 2))
    for f in CHORD:
        for mult, g in ((2.0, 1.0), (4.0, 0.35)):
            up += d.pan(d.sine(f * mult * 2.0 ** (rng.uniform(-6, 6) / 1200.0), n, rng.random()) * g, rng.uniform(-1, 1))
    up = up / 7.0 * (np.clip((t - hit + 0.3) / 0.7, 0, 1) ** 2 * np.exp(-np.maximum(t - hit - 0.4, 0) / 0.6))[:, None]
    m = secs(hit)
    air = np.zeros(n)
    air[:m] = d.sweep(d.noise(m, rng, "white"), "bp", d.glide(m, 1500, 10000, 1.3), q=2.0) * np.linspace(0, 1, m) ** 3
    air[m:] = d.bp(d.noise(n - m, rng, "white"), 6000, 12000, 2) * d.decay(n - m, 0.35) * 0.6
    gl = np.zeros(n)
    gl[:m] = d.sine(d.glide(m, 1046.5, 2093.0, 1.5)) * np.linspace(0, 1, m) ** 2
    sp = np.zeros((n, 2))
    for _ in range(40):
        k = secs(rng.uniform(0.02, 0.06) * 3)
        ping = d.sine(rng.uniform(3000, 9000), k) * d.perc(k, 0.001, k / SR) * rng.uniform(0.3, 1.0)
        a = secs(hit + abs(rng.normal(0, 0.45)))
        if a + k < n:
            sp[a:a + k] += d.pan(ping, rng.uniform(-1, 1))
    dry = pad + up * 0.5 + d.widen(air, rng, 0.6) * 0.5 + d.stereo(gl) * 0.08 + sp * 0.12
    return d.finish(d.reverb(dry, t60=3.0, mix=0.35, bright=0.7, seed=int(rng.integers(1 << 30))), fade_in=0.02, fade_out=1.0, tail_db=-55.0), {"hit": hit}


@preset("reveal_swell", "Choir-like pad", "cinematic", "transition", level=-20.0, heard="kept",
        use="A swell that opens on a title; warm, choir-like")
def reveal_swell_choir(rng):
    """Sixteen saw voices on C4 E4 G4 D5, each with its own slow vibrato and drift, through two sets of vowel resonances:
    a closed 'oo' (350, 750, 2500 Hz) crossfading to an open 'ah' (800, 1150, 2900, 3900 Hz) as the swell reaches the
    sync point at 2.2 s, with breath noise through the same resonances, in a 3.5 s hall. A stylised pad, not a voice;
    the formant values are from memory [K]."""
    hit, total = 2.2, 5.6
    n = secs(total)
    t = np.arange(n) / SR
    src = np.zeros((n, 2))
    for f in (261.63, 329.63, 392.0, 587.33):
        for _ in range(4):
            vib = 1.0 + 0.004 * np.sin(TAU * rng.uniform(4.6, 5.8) * t + rng.uniform(0, TAU)) + 0.003 * d.lp(rng.standard_normal(n), 2, 2) * 60
            src += d.pan(d.saw(f * 2.0 ** (rng.uniform(-9, 9) / 1200.0) * vib, phase=rng.random()), rng.uniform(-0.9, 0.9))
    src = src / 16.0 + d.stereo(d.noise(n, rng, "pink")) * 0.25
    oo = formants(src, [(350, 90, 1.0), (750, 110, 0.5), (2500, 200, 0.12)])
    ah = formants(src, [(800, 130, 1.0), (1150, 150, 0.7), (2900, 220, 0.3), (3900, 300, 0.2)])
    openness = np.clip(t / hit, 0, 1) ** 2.5
    y = (oo * (1.0 - openness)[:, None] + ah * openness[:, None]) * swell_env(n, hit, 1.8, 2.6, hold=0.35)[:, None]
    return d.finish(d.reverb(y, t60=3.5, mix=0.4, bright=0.5, seed=int(rng.integers(1 << 30))), fade_in=0.05, fade_out=1.0, tail_db=-55.0), {"hit": hit}


@preset("reveal_swell", "Short rise and ping", "ui", "accent", level=-22.0, heard="kept",
        use="A quick reveal in an app or explainer; one ping")
def reveal_swell_ui(rng):
    """0.7 s of noise rising 2 to 9 kHz with a cubic ease-in, then one small bell (modal, 1319 Hz, 0.8 s) and two faint
    high pings on the sync point. Lighter than the `reveal` recipe with lead=0.7: one note and no sparkle bed."""
    hit = 0.7
    m = secs(hit)
    air = d.sweep(d.noise(m, rng, "white"), "bp", d.glide(m, 2000, 9000, 1.4), q=1.6) * np.linspace(0, 1, m) ** 3
    k = secs(1.2)
    bell = d.modal([1318.5 * r for r in (1.0, 2.76, 5.4, 8.93)], [0.8, 0.45, 0.25, 0.12], [1.0, 0.4, 0.2, 0.1], k, rng, hardness=0.6)
    pings = sum(d.pad_to(np.concatenate([np.zeros(secs(a)), d.sine(f, secs(0.2)) * d.perc(secs(0.2), 0.001, 0.12)]), k) * 0.15
                for a, f in ((0.06, 5274.0), (0.13, 7040.0)))
    out = d.layer([(d.widen(d.fade(air, 0.0, 0.01), rng, 0.5), 0, -12), (bell + pings, hit, 0)])
    return d.finish(d.reverb(out, t60=0.6, mix=0.12, bright=0.7, seed=int(rng.integers(1 << 30))), fade_out=0.2, tail_db=-55.0), {"hit": hit}


# ================================================================ reverse_cymbal
OSC_808 = (205.3, 304.4, 369.6, 522.7, 540.0, 800.0)          # the six square oscillators of the TR-808 cymbal circuit [S]


def metal(n, rng, freqs=OSC_808, scale=1.0, ring=0.0):
    """Six free-running squares at unrelated pitches, summed: the dense metallic cluster a drum machine makes cymbals from.

    ring adds the products of pairs (ring modulation), which fills the gaps between the partials."""
    sq = [d.square(f * scale, n, phase=rng.random()) for f in freqs]
    x = sum(sq) / 6.0
    if ring:
        x = x + ring * (sq[0] * sq[3] + sq[1] * sq[5] + sq[2] * sq[4]) / 3.0
    return x


def crash(rng, seconds=3.0, t60=2.7, noise_mix=0.5, ring=0.6, bloom=0.03):
    """A crash cymbal, stereo: the six-oscillator cluster split into three bands with their own decays, plus noise bands.

    Fitted to a sampled crash [M]: 2-7 kHz level with each other, 7-10 kHz 6 dB down, a short burst of 200-1000 Hz at the
    stroke, about 20 dB of decay in the first 0.9 s. The top band dies first, as in the 808 circuit. On its own, as a
    forward crash, it is not a preset; played backwards it is the reverse cymbal."""
    n = secs(seconds)
    t = np.arange(n) / SR
    m = metal(n, rng, ring=ring) + 0.5 * metal(n, rng, scale=1.347, ring=ring)
    grow = 1.0 - 0.6 * np.exp(-t / bloom)                     # a crash blooms for a few tens of ms after the stick lands
    top = d.hp(m, 1600, 4)                                    # the squares' own low notes must not ring on, or the wash has a pitch
    bands = [(d.bp(m, 350, 1000, 2), 0.45, 0.6, 1.0), (d.bp(top, 2000, 4500, 2), t60, 1.0, grow),
             (d.bp(top, 4500, 9000, 2), t60 * 0.95, 2.1, grow), (d.hp(top, 8000, 2), t60 * 0.6, 1.7, grow)]
    y = sum(b * d.decay(n, dec) * g * gr for b, dec, g, gr in bands)
    hiss = [(d.bp(d.noise(n, rng, "white"), 350, 1000, 2), 0.4, 0.5), (d.bp(d.noise(n, rng, "white"), 2000, 5000, 2), t60 * 0.9, 1.3),
            (d.bp(d.noise(n, rng, "white"), 5000, 12000, 2), t60 * 0.8, 1.5), (d.hp(d.noise(n, rng, "white"), 11000, 2), t60 * 0.5, 0.7)]
    y = y + noise_mix * sum(b * d.decay(n, dec) * g for b, dec, g in hiss) * grow
    k = secs(0.004)
    y[:k] += d.hp(rng.standard_normal(k), 1500, 1) * np.exp(-np.arange(k) / (k / 3.0)) * 0.25
    y = y * (1.0 + 0.06 * np.sin(TAU * 3.1 * t) * np.exp(-t / 0.8))   # the plate wobbling after the stroke
    return d.widen(y, rng, 0.45)


def reversed_crash(rng, seconds, wet=0.0, room=2.0, **kw):
    """A crash sized to the length, optionally put in a room first, played backwards so it ends at full level on the stroke."""
    c = crash(rng, seconds * 1.1, t60=seconds * 1.35, **kw)
    if wet:
        c = d.reverb(c, t60=room, mix=wet, bright=0.7, seed=int(rng.integers(1 << 30)))
    n = secs(seconds)
    y = d.reverse(c[:n])
    return d.fade(y, min(0.3, seconds * 0.25), 0.002), n / SR


@preset("reverse_cymbal", "1 second, dry", "youtube", "transition", level=-20.0, heard="kept",
        use="A quick build into a cut or drop; one second")
def reverse_cymbal_short(rng):
    """The crash (six 808 squares plus noise bands) made with a 1.35 s decay, cut to 1.0 s and reversed, no room, ending
    dead on its own stick stroke with a 2 ms fade; the last few milliseconds are the reversed stick hit. The sync point
    is the last sample."""
    y, hit = reversed_crash(rng, 1.0)
    return d.finish(y, fade_in=0.01, fade_out=0.002, tail_db=None), {"hit": hit}


@preset("reverse_cymbal", "2 seconds, roomy", "cinematic", "transition", level=-20.0, heard="kept",
        use="Swelling into the next scene or chorus; two seconds")
def reverse_cymbal_medium(rng):
    """The same crash with a 3 s decay, put in a 1.5 s room and then reversed (reverb before reversing gives a smoother,
    longer swell), cut to 2.2 s. Ends on the sync point."""
    y, hit = reversed_crash(rng, 2.2, wet=0.35, room=1.5)
    return d.finish(y, fade_in=0.01, fade_out=0.002, tail_db=None), {"hit": hit}


@preset("reverse_cymbal", "4.5 seconds, wide", "cinematic", "transition", level=-20.0, heard="kept",
        use="A slow build into a big reveal, then silence")
def reverse_cymbal_long(rng):
    """A 6 s-decay crash with more noise wash and less metal, in a 3 s hall, reversed and cut to 4.5 s. Wide. Made to
    stop on the cut, the sync point, with nothing after it."""
    y, hit = reversed_crash(rng, 4.5, wet=0.5, room=3.0, noise_mix=0.8, ring=0.4)
    return d.finish(y, fade_in=0.05, fade_out=0.002, tail_db=None), {"hit": hit}


@preset("reverse_cymbal", "8-bit noise swell", "8-bit", "transition", level=-22.0, heard="kept", use="A build into a cut in a retro game")
def reverse_cymbal_8bit(rng):
    """No reversal: a console noise channel whose volume climbs through 16 levels, one step per three video frames, and
    whose clock rate steps up twice, then stops dead on the sync point. The volume steps are a staircase you can hear;
    that is the hardware."""
    n = secs(0.8)
    t = np.arange(n) / SR
    rate = np.where(t < 0.3, 9000.0, np.where(t < 0.6, 14000.0, 22000.0))
    x = lfsr_noise(n, rate) * steps((t / t[-1]) ** 1.5, 16, 20.0)
    return d.finish(x * 0.5, fade_in=0.0, fade_out=0.001, tail_db=None), {"hit": n / SR}
