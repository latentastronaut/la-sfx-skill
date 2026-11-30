"""Edit: tape and motion. Swipes and slides, record scratches, tape stops and starts, rewinds and fast-forwards, slow
motion and speed ramps, the censor bleep.

Everything that changes speed is one mechanism: a source read through a speed curve (`varispeed`), as tape or a record
is read. With no music to act on, the source is made here: `programme` (a few seconds of made-up music with a beat) or a
bare tone or noise, so each effect exists both on music and as something to lay over any footage.

In the notes on how each is made, [S] marks a value a published source states, [M] one measured from a reference
recording (used as a reference only, no samples taken), [K] something remembered and not checked, and [I] a guess.
"""
import numpy as np
from scipy import signal

import sfx_dsp as d
import sfx_more  # noqa: F401  (registers vinyl, laid under the turntable brake)
import sfx_recipes as R
from sfx_dsp import SR, secs
from sfx_presets import preset, sound

sound("swipe_slide", "Swipe and slide")
sound("record_scratch", "Record scratch")
sound("tape_stop_start", "Tape stop and start")
sound("rewind_ff", "Rewind, fast-forward")
sound("slowmo_down", "Slow-motion pitch-down")
sound("bleep", "Censor bleep")

BPM = 112.0
BEAT = 60.0 / BPM


# ---------------------------------------------------------------- helpers
def midi_hz(midi):
    """A MIDI note number as Hz (A4 = 69 = 440 Hz)."""
    return 440.0 * 2.0 ** ((midi - 69) / 12.0)


def read_at(x, pos, wrap=False):
    """Read mono x at fractional sample positions with cubic interpolation. Outside the source is silence, unless wrap."""
    if wrap:
        pos = np.mod(pos, len(x) - 4) + 1.0
    i = np.floor(pos).astype(int)
    f = pos - i
    ok = (i >= 1) & (i < len(x) - 2)
    i = np.clip(i, 1, len(x) - 3)
    a, b, c, e = x[i - 1], x[i], x[i + 1], x[i + 2]
    y = b + 0.5 * f * (c - a + f * (2 * a - 5 * b + 4 * c - e + f * (3 * (b - c) + e - a)))
    return np.where(ok, y, 0.0)


def varispeed(x, speed, start=0.0, wrap=False, jump=None):
    """Play mono x through a speed curve (1 = normal, 0 = stopped, negative = backwards), like tape or a record.

    The speed is integrated into read positions. Above normal speed the source is read from copies low-passed an
    octave apart, blended by speed, so fast passages squeal instead of aliasing. `jump` adds a position offset in
    samples per output sample (for a stylus that hops grooves).
    """
    sp = np.asarray(speed, dtype=float)
    pos = start * SR + np.concatenate([[0.0], np.cumsum(sp[:-1])])
    if jump is not None:
        pos = pos + jump
    top = float(np.max(np.abs(sp)))
    if top <= 1.05:
        return read_at(x, pos, wrap)
    octs = int(np.ceil(np.log2(top)))
    lev = np.clip(np.log2(np.maximum(np.abs(sp), 1e-6)), 0.0, octs)
    out = np.zeros(len(sp))
    for k in range(octs + 1):
        w = np.clip(1.0 - np.abs(lev - k), 0.0, 1.0)
        if w.max() > 0:
            src = x if k == 0 else signal.sosfiltfilt(signal.butter(8, 0.45 * SR / 2 ** k, fs=SR, output="sos"), x)
            out += w * read_at(src, pos, wrap)
    return out


def path(*pts, smooth=0.004):
    """A speed curve through (seconds, speed) points, straight between them, corners rounded as a hand or a motor would."""
    t = np.arange(secs(pts[-1][0])) / SR
    r = np.interp(t, [p[0] for p in pts], [p[1] for p in pts])
    k = secs(smooth)
    if k > 1:
        w = np.hanning(2 * k + 1)
        r = np.convolve(np.pad(r, k, mode="edge"), w / w.sum(), mode="valid")
    return r


def jitter(rng, n, amount, rate=35.0):
    """A slow random wobble around 1: no hand or motor holds a speed exactly."""
    w = d.lp(rng.standard_normal(n), rate, 2)
    return 1.0 + amount * w / (np.sqrt(np.mean(w * w)) + 1e-12)


def programme(rng, seconds):
    """A few seconds of plausible music (mono): a four-chord vamp with pad, bass, plucked stabs, a lead line, kick, snare, hats.

    It exists to be stopped, scratched and rewound: it needs held pitch (so a speed change is heard as pitch) and a
    beat (so it is heard as tempo). Chords change every two beats; the file starts on a kick.
    """
    n = secs(seconds)
    out = np.zeros(n + secs(1.5))

    def put(x, t, g):
        i = secs(t) if t > 0 else 0
        if i < n:
            x = x[:len(out) - i]
            out[i:i + len(x)] += x * g

    chords = [(57, 60, 64, 67), (53, 57, 60, 64), (55, 59, 62, 67), (52, 55, 59, 64)]   # Am7, Fmaj7, G, Em7
    scale = [69, 72, 74, 76, 79, 81]
    step = int(rng.integers(1, 5))
    half = 2 * BEAT
    for k in range(int(np.ceil(seconds / half))):
        t0, ch, m = k * half, chords[k % 4], secs(half)
        pad = sum(d.saw(midi_hz(p) * c, m, phase=rng.random()) for p in ch for c in (0.996, 1.004))
        put(d.fade(d.lp(pad, 3500, 2), 0.02, 0.03), t0, 0.04)
        root, b = midi_hz(ch[0] - 24), secs(BEAT * 0.45)
        for off in (0.0, 0.75, 1.5):
            put((d.lp(d.saw(root, b), 600, 2) + d.sine(root, b)) * d.perc(b, 0.004, 0.35), t0 + off * BEAT, 0.32)
        for off in (0.5, 1.5):
            for j, p in enumerate(ch):
                put(d.pluck(midi_hz(p), secs(0.5), rng, t60=0.7, bright=0.8), t0 + off * BEAT + 0.006 * j, 0.14)
        for e in range(4):
            te, L, h = t0 + e * BEAT / 2, secs(BEAT * 0.5), secs(0.05)
            if rng.random() < 0.75:
                step = int(np.clip(step + rng.integers(-2, 3), 0, len(scale) - 1))
                f = midi_hz(scale[step])
                put((d.triangle(f, L) + 0.25 * d.square(f, L, 0.3)) * d.perc(L, 0.004, 0.3), te, 0.17)
            put(d.hp(d.noise(h, rng), 7000, 2) * d.perc(h, 0.0005, 0.04), te, 0.8 if e % 2 else 0.5)
        K, S = secs(0.25), secs(0.18)
        put(d.sine(d.glide(K, 130, 45, 0.5)) * d.perc(K, 0.001, 0.25), t0, 0.6)
        put(d.bp(d.noise(S, rng), 900, 7000, 2) * d.perc(S, 0.001, 0.14) * 3.0 + d.sine(185.0, S) * d.perc(S, 0.001, 0.08) * 0.5,
            t0 + BEAT, 0.33)
    y = out[:n]
    return d.fade(d.saturate(y / np.max(np.abs(y)) * 0.9, 1.3), 0.002, 0.005)


def ahh(rng, seconds=0.8):
    """The battle-record 'ahhh' as measured by Hansen et al. [S]: no clear pitch, a noise band about 1 kHz wide whose
    centre wobbles around 1.2-1.5 kHz and falls 330 cents over the sample, with weaker noise up to about 8 kHz."""
    n = secs(seconds)
    t = np.arange(n) / SR
    c = d.glide(n, 1450.0, 1450.0 * 2.0 ** (-330.0 / 1200.0)) * (1.0 + 0.07 * np.sin(2 * np.pi * 6.0 * t))
    main = d.sweep(d.sweep(d.noise(n, rng, "white"), "bp", c, q=1.2), "bp", c, q=1.2)
    air = d.bp(d.noise(n, rng, "white"), 2000, 7500, 2) * d.db(-14)
    return (main * 2.0 + air) * d.perc(n, 0.008, seconds * 2.2) * 3.0


def needle(rng, r):
    """Stylus noise: hiss and crackle whose level and click rate follow how fast the groove moves under the needle."""
    n, a = len(r), np.clip(np.abs(r), 0.0, 3.0)
    hiss = d.bp(d.noise(n, rng, "white"), 1800, 8500, 2) * a ** 0.8
    clicks = (rng.random(n) < 180.0 * a / SR) * np.clip(rng.pareto(1.5, n), 0, 8) * rng.choice([-1.0, 1.0], n)
    return hiss * 0.5 + d.lp(clicks, 6000, 2) * 0.15


def dull(x, r, top=20000.0):
    """The head or cartridge hears less top as the medium slows: a low-pass that follows the speed (KVR, SP-404 'FLT MOD')."""
    return d.sweep(x, "lp", np.clip(top * np.abs(r), 100.0, 20000.0), q=0.707)


def speed_gain(r, knee=0.3, power=0.5):
    """Level that falls with speed below `knee` and reaches zero smoothly at 2% speed (a hard mute there clicks)."""
    a = np.abs(r)
    return np.clip(a / knee, 0.0, 1.0) ** power * np.clip((a - 0.02) / 0.06, 0.0, 1.0)


def clunk(rng, weight=1.0):
    """A transport stopping: a dull knock (noise under 500 Hz), a 90 Hz body that dies in 40 ms, a little plastic on top."""
    m = secs(0.14)
    t = np.arange(m) / SR
    return (d.lp(d.noise(m, rng), 500, 2) * 3.0 * d.perc(m, 0.001, 0.09) + np.sin(2 * np.pi * 90.0 * t) * np.exp(-t / 0.04) * 0.9 * weight
            + d.bp(d.noise(m, rng), 1500, 5000, 2) * d.perc(m, 0.0005, 0.03) * 0.8)


def transport(rng, seconds, f_from, f_to, ticks=14.0, spin=0.22, brake=0.1):
    """A tape transport winding: motor whine and its fifth, a narrow gear-mesh band that tracks the motor, reel ticks whose
    rate follows the motor, tape rush. It spins up, drifts from f_from to f_to, and brakes at the end.
    No steady low hum: a head-drum hum under the whir made a VHS rewind drone like a power tool."""
    n = secs(seconds)
    t = np.arange(n) / SR
    s = (1.0 - np.exp(-t / (spin / 3.0))) * np.clip((seconds - t) / brake, 0.0, 1.0) ** 0.7
    f = d.glide(n, f_from, f_to) * (0.25 + 0.75 * s)
    motor = d.bp(d.saw(f) * 0.5 + d.saw(f * 1.498 * (1.0 + 0.01 * np.sin(2 * np.pi * 6.0 * t))) * 0.3, 500, 2600, 2)
    mesh = d.sweep(d.noise(n, rng), "bp", f * 6.3, q=9.0)
    frac = (np.cumsum(ticks * f / f.mean()) / SR) % 1.0
    rattle = d.hp(d.noise(n, rng), 2000, 2) * np.exp(-frac * 9.0)
    rush = d.bp(d.noise(n, rng, "pink"), 2500, 7000, 2)
    return (motor * 0.5 + mesh * 0.6 + rattle * 0.8 + rush * 0.4) * s


def formants(x, freqs, q=8.0):
    """Vowel colour: three parallel resonances."""
    return sum(signal.lfilter(*signal.iirpeak(f, q, fs=SR), x) * g for f, g in zip(freqs, (1.0, 0.6, 0.35)) if f < SR * 0.42)


def babble(rng, seconds, up, rate=18.0, backwards=False):
    """Speech-like chatter at a multiple `up(t)` of normal speed: short vowel grains (a saw through formants), pitch and
    formants both scaled, which is what playing a voice fast does. backwards flips each grain so it swells and cuts."""
    vowels = [(730, 1090, 2440), (270, 2290, 3010), (570, 840, 2410), (440, 1020, 2240), (300, 870, 2240), (530, 1840, 2480)]
    n = secs(seconds)
    out = np.zeros(n + secs(0.1))
    t = 0.0
    while t < seconds:
        u, g = up(t), secs(rng.uniform(0.025, 0.06))
        f0 = rng.uniform(120, 260) * u
        x = formants(d.saw(d.glide(g, f0, f0 * rng.uniform(0.8, 1.25))), [f * u for f in vowels[int(rng.integers(len(vowels)))]])
        x = x * d.perc(g, 0.004, g / SR * 1.6) * rng.uniform(0.5, 1.0)
        i = secs(t)
        out[i:i + g] += x[::-1] if backwards else x
        t += max(0.02, rng.exponential(1.0 / rate))
    return out[:n]


def swish(rng, seconds, f_a, f_b, peak, q=1.5, octave=-8.0, color="pink"):
    """Noise through a band-pass whose centre sweeps f_a to f_b, under a sin^2-like swell peaking at `peak` (0-1 of the
    length). Returns the sound and the time of the peak."""
    n = secs(seconds)
    u = np.linspace(0.0, 1.0, n)
    env = np.where(u < peak, np.sin(0.5 * np.pi * u / peak) ** 2, np.cos(0.5 * np.pi * (u - peak) / (1.0 - peak)) ** 2)
    fc = d.glide(n, f_a, f_b)

    def band(f):                                              # two passes: one biquad's skirts are so wide the sweep hardly shows
        return d.sweep(d.sweep(d.noise(n, rng, color), "bp", f, q=q), "bp", f, q=q)

    x = band(fc)
    if octave is not None:
        x = x + band(np.minimum(fc * 2.0, 16000.0)) * d.db(octave)
    return x * env, int(peak * (n - 1)) / SR


def tone1k(seconds, edge=0.003, freq=1000.0):
    n = secs(seconds)
    return d.fade(d.sine(freq, n), edge, edge)


# ================================================================ swipe_slide
@preset("swipe_slide", "Swipe right", "ui", "feedback", level=-23.0, heard="kept", use="Swiping to the next screen or photo; rising")
def swipe_slide_ui_right(rng):
    """Pink noise through a band-pass (Q 1.5) whose centre rises 800 to 4000 Hz in 180 ms under a sin^2 swell, an
    octave-up copy 8 dB down, panned gently left to right. No room, no tone. The range and the length are a guess [I]:
    no published figures for interface swipes could be read."""
    x, _ = swish(rng, 0.18, 800, 4000, 0.45)
    return d.finish(d.pan(x, np.linspace(-0.45, 0.45, len(x))), fade_in=0.004, fade_out=0.02)


@preset("swipe_slide", "Swipe left", "ui", "feedback", level=-23.0, heard="kept", use="Swiping back to the previous screen; falling")
def swipe_slide_ui_left(rng):
    """The mirror of the right swipe: the centre falls 4000 to 800 Hz in 180 ms, panned right to left. Same recipe,
    opposite motion, so the pair reads as there-and-back."""
    x, _ = swish(rng, 0.18, 4000, 800, 0.4)
    return d.finish(d.pan(x, np.linspace(0.45, -0.45, len(x))), fade_in=0.004, fade_out=0.02)


@preset("swipe_slide", "Panel slides up", "ui", "feedback", level=-23.0, heard="kept", use="A menu or card slides up and clicks into place")
def swipe_slide_ui_up_in(rng):
    """A panel sliding up into place: the centre rises 600 to 5000 Hz over 220 ms with the swell peaking late (75%), then
    a faint 12 ms 1800 Hz tick, 14 dB under the swish, where it lands. Centred. The sync point is the tick."""
    x, at = swish(rng, 0.22, 600, 5000, 0.75, q=1.2)
    m = secs(0.012)
    tick = d.sine(1800.0, m) * d.perc(m, 0.0005, 0.02) * np.max(np.abs(x)) * d.db(-14)
    return d.finish(d.layer([(x, 0, 0), (tick, at, 0)]), fade_in=0.004, fade_out=0.015), {"land": at}


@preset("swipe_slide", "Panel drops away", "ui", "feedback", level=-23.0, heard="kept", use="Dismissing a pop-up or closing a panel")
def swipe_slide_ui_down_out(rng):
    """A panel dropping away: loudest at once (the swell peaks at 18%, 43 ms in), then the centre falls 5000 to 500 Hz
    over 240 ms while a low-pass closes with it, so it leaves rather than arrives. Centred, no tick."""
    x, _ = swish(rng, 0.24, 5000, 500, 0.18, q=1.2)
    x = d.sweep(x, "lp", d.glide(len(x), 12000, 900), q=0.707)
    return d.finish(x, fade_in=0.004, fade_out=0.03)


@preset("swipe_slide", "Fingertip on glass", "ui", "feedback", level=-23.0, heard="kept", use="A finger flicks across a phone screen; soft hush")
def swipe_slide_ui_glass(rng):
    """Touch, then hush, fitted to the wyzowl sfx-kit's 'swipe-fast-soft' recording [M]: a 10 ms low touch (most energy
    250-2000 Hz), then a broad band of noise, strongest 700-5000 Hz, at full level by 40 ms and 15 dB down by 130 ms, its
    top dying faster than its middle (a low-pass closing from 3.8 kHz to 900 Hz). No band-pass sweep: in the reference
    the swell and the dulling carry the motion."""
    n = secs(0.2)
    t = np.arange(n) / SR
    env = np.exp(-0.5 * ((t - 0.05) / np.where(t < 0.05, 0.014, 0.05)) ** 2)
    hush = d.sweep(d.hp(d.noise(n, rng, "white"), 450, 1), "lp", d.glide(n, 3800, 900), q=0.707) * env * jitter(rng, n, 0.12, 60.0)
    m = secs(0.02)
    touch = d.bp(d.noise(m, rng), 150, 900, 2) * d.perc(m, 0.0005, 0.016) * 2.2
    return d.finish(d.layer([(hush, 0, 0), (touch, 0, 0)]), fade_in=0.0005, fade_out=0.03)


# ================================================================ record_scratch
def _on_scratch(rng, r, n_lead, src, start=0.0, grit=0.4, wrap=False):
    """Music read through r; from n_lead on, level follows hand speed (Hansen: level correlates 0.8 with record speed) and the needle is heard."""
    r = r.copy()
    r[n_lead:] *= jitter(rng, len(r) - n_lead, 0.15)
    y = varispeed(src, r, start=start, wrap=wrap)
    g = np.ones(len(r))
    g[n_lead:] = np.clip(np.abs(r[n_lead:]), 0.0, 1.6) ** 0.6
    nd = needle(rng, r)
    nd[:n_lead] = 0.0
    m = secs(0.06)
    grab = d.lp(d.noise(m, rng), 180, 2) * d.perc(m, 0.001, 0.05) * 2.0      # the hand landing on the record
    out = y * g + nd * grit
    out[n_lead:n_lead + m] += grab
    return out


@preset("record_scratch", "Music, then scratch", "youtube", "accent", level=-19.0, heard="kept",
        use="Record scratch, freeze frame; music, then back-and-forth scratch")
def record_scratch_music_freeze(rng):
    """The 'record scratch, freeze frame' sting: two beats of made-up music (a four-chord vamp with a beat), then the
    record is grabbed and dragged back at about 2.8x, forward at 1.9x and back again to a stop in 0.46 s, then nothing.
    The music is read through a speed curve with reversals (variable-rate resampling), with 15% hand jitter, level
    following hand speed, and stylus hiss and crackle that grow with speed. Stroke lengths (110-160 ms) and speeds sit
    inside the measured DJ ranges [S: Hansen et al.]; how film stings are made is undocumented, so the gesture itself is
    a guess [I]. The sync point is the grab."""
    lead = 2 * BEAT
    r = path((0, 1), (lead, 1), (lead + 0.02, -2.8), (lead + 0.13, -1.6), (lead + 0.16, 1.9), (lead + 0.25, 1.2),
             (lead + 0.28, -1.4), (lead + 0.44, 0.0), (lead + 0.46, 0.0))
    y = _on_scratch(rng, r, secs(lead), programme(rng, 4.0))
    return d.finish(d.widen(y, rng, 0.15), fade_out=0.004), {"scratch": lead}


@preset("record_scratch", "Music, then rip", "youtube", "accent", level=-19.0, heard="kept",
        use="Record scratch, freeze frame; music, then one backward rip")
def record_scratch_music_rip(rng):
    """Two beats of the same made-up music, then a single backspin: speed snaps to -3.2x in 15 ms and dies away
    exponentially (time constant 110 ms), so the music squeals backwards and sinks to a stop in about 0.4 s. One gesture
    instead of three; the pitch span is over three octaves, in line with the measured direction-change glides [S: mean
    2109 cents, up to 7 octaves]."""
    lead, T = 2 * BEAT, 0.42
    t = np.arange(secs(T)) / SR
    rip = -3.2 * np.exp(-t / 0.11) * np.clip((T - t) / 0.03, 0, 1)
    r = np.concatenate([np.ones(secs(lead)), rip])
    r[secs(lead):secs(lead) + secs(0.015)] = np.linspace(1.0, rip[secs(0.015)], secs(0.015))
    y = _on_scratch(rng, r, secs(lead), programme(rng, 4.0))
    return d.finish(d.widen(y, rng, 0.15), fade_out=0.004), {"scratch": lead}


@preset("record_scratch", "Bare scratch", "youtube", "accent", level=-19.0, heard="kept",
        use="Record scratch, freeze frame; works over any footage")
def record_scratch_bare(rng):
    """Works over any footage: no music lead-in, starting on the first sample. The source is the DJ's own: a stand-in
    for the battle-record 'ahhh', which Hansen et al. measured as pitchless noise about 1 kHz wide centred 1.2-1.5 kHz,
    falling 330 cents over 0.7 s [S]. It is dragged forward, back and forward (2.2x, -2.6x, 1.6x) to a stop in 0.36 s
    through the same resampler, with needle noise."""
    r = path((0, 2.2), (0.09, 1.2), (0.11, -2.6), (0.22, -1.2), (0.24, 1.6), (0.34, 0.0), (0.36, 0.0), smooth=0.003)
    y = _on_scratch(rng, r, 0, np.tile(ahh(rng, 0.8), 2), start=0.25, grit=0.15)
    return d.finish(y, fade_in=0.002, fade_out=0.004)


@preset("record_scratch", "DJ scratching", "youtube", "accent", level=-20.0, heard="kept",
        use="A hip-hop or DJ moment; a short scratching solo")
def record_scratch_dj_phrase(rng):
    """Hip-hop scratching, not the comedy sting: a short turntablist phrase on the same 'ahhh' source, built from the
    measured numbers [S]: half-sine hand strokes of 155 ms and 73 ms (the two typical gesture durations), speeds 1.2-1.8x
    with one pair at 3.3x, backward strokes 11% faster than forward, a 20-turns-a-second scribble, then the sample
    released at normal speed. A crossfader gate (2 ms edges) mutes the turn-arounds, as in 70-90% of real direction
    changes."""
    strokes = [(0.155, 1.3), (0.155, 1.4), (0.073, 1.6), (0.073, 1.8), (0.155, 1.2), (0.155, 1.5), (0.073, 3.3), (0.073, 3.3)]
    strokes += [(0.05, 1.3)] * 6
    parts = []
    for k, (dur, peak) in enumerate(strokes):
        u = np.linspace(0, 1, secs(dur))
        parts.append((1.0 if k % 2 == 0 else -1.11) * peak * np.sin(np.pi * u) ** 0.8)
    parts.append(path((0, 0), (0.03, 1.0), (0.5, 1.0)))
    r = np.concatenate(parts)
    n_free = len(parts[-1])
    r[:-n_free] *= jitter(rng, len(r) - n_free, 0.12)
    src = np.concatenate([np.zeros(secs(0.06)), ahh(rng, 0.8)])
    y = varispeed(src, r, start=0.3)                         # mid-sample: the faster back strokes drift about 0.13 s towards its start
    gate = (np.abs(r) > 0.4).astype(float)
    k = secs(0.002)
    gate = np.convolve(gate, np.hanning(2 * k + 1) / k, mode="same").clip(0, 1)
    y = y * gate * np.clip(np.abs(r), 0, 1.6) ** 0.6 + needle(rng, r) * 0.25 * gate
    return d.finish(y, fade_in=0.002, fade_out=0.02)


# ================================================================ tape_stop_start
def _stop(src, lead, T, power, rng=None, flutter=0.0, gain_power=0.5, top=20000.0):
    """lead seconds at speed 1, then r = (1 - t/T)^power to zero. Darkens and fades with the speed; silent below 2% speed."""
    n = secs(T)
    r = np.concatenate([np.ones(secs(lead)), (1.0 - np.linspace(0, 1, n)) ** power])
    if flutter:
        t = np.arange(len(r)) / SR
        r = r * (1.0 + flutter * (np.sin(2 * np.pi * 0.8 * t) + 0.5 * np.sin(2 * np.pi * 7.0 * t)))
    y = dull(varispeed(src, r), r, top)
    return y * speed_gain(r, 0.3, gain_power)


@preset("tape_stop_start", "Tape stop, slow", "retro-tech", "transition", level=-20.0, heard="kept",
        use="Video stops like a tape; slow, with music in it")
def tape_stop_start_stop_linear(rng):
    """Two beats of made-up music with tape hiss, then the classic stop: speed falls in a straight line to zero over 1.2 s
    (the 'linear wind down' of the KVR and Sound on Sound write-ups [S]: one second of delay growth per second).
    Variable-rate resampling, a low-pass at 20 kHz times the speed, level fading below 30% speed, 0.4% wow and flutter.
    In a linear stop the first tenth of the time costs under 2 semitones and the last tenth more than three octaves.
    Marks: stop (the sync point, where the stop begins) and stopped."""
    lead, T = 2 * BEAT, 1.2
    src = programme(rng, 4.0)
    src = src + d.hp(d.noise(len(src), rng, "pink"), 3000, 1) * d.db(-22)
    return d.finish(_stop(src, lead, T, 1.0, flutter=0.004), fade_out=0.004, tail_db=None), {"stop": lead, "stopped": (secs(lead) + secs(T)) / SR}


@preset("tape_stop_start", "Tape stop, quick", "youtube", "transition", level=-19.0, heard="kept",
        use="Stopping dead on a punchline; quick, with music in it")
def tape_stop_start_stop_quick(rng):
    """The fast version editors drop on a punchline: one beat of music, then a 450 ms stop with the curve
    r = (1 - t/T)^0.6, which holds speed longer and then drops off a cliff (the 'slow initial change that accelerates' end
    of FL Studio's Warp control [S]). Dry, no hiss. Marks: stop and stopped."""
    lead, T = BEAT, 0.45
    return d.finish(_stop(programme(rng, 3.0), lead, T, 0.6), fade_out=0.004, tail_db=None), {"stop": lead, "stopped": (secs(lead) + secs(T)) / SR}


@preset("tape_stop_start", "Bare tape stop", "youtube", "transition", level=-20.0, heard="kept",
        use="Video stops like a tape; works over any footage")
def tape_stop_start_stop_bare(rng):
    """No music: lays over any footage whose own sound you are cutting. Saws on A2, E3 and A3 (doubled a little sharp)
    whose phase is accumulated from f times r(t), so there is no resampling and no aliasing; r = 1 - t/T over 0.5 s,
    a low-pass at 4 kHz times r, level falling with speed. A synth-like 'bwooo' on its own."""
    T = 0.5
    n = secs(T)
    r = np.concatenate([np.ones(secs(0.05)), 1.0 - np.linspace(0, 1, n)])
    y = sum(d.saw(f * r, phase=rng.random()) * g for f, g in ((110.0, 1.0), (164.8, 0.6), (220.0, 0.7), (221.2, 0.5)))
    y = d.sweep(y, "lp", np.clip(4000.0 * r, 80.0, 4000.0), q=0.9) * speed_gain(r, 0.5)
    return d.finish(y, fade_in=0.004, fade_out=0.004)


@preset("tape_stop_start", "Turntable brake", "retro-tech", "transition", level=-20.0, heard="kept",
        use="Music stops like a record player; with vinyl crackle")
def tape_stop_start_turntable_brake(rng):
    """A DJ pressing stop: two beats of made-up music with vinyl crackle (the `vinyl` recipe under it, so the crackle
    slows with the record), then r = (1 - t/T)^1.3 over 0.8 s: a brake that bites at once and eases at the end. Level
    falls in proportion to speed (a cartridge's output is groove velocity) and the top is left open (no tape-head
    dulling), which is what tells it from the tape takes. No source gives a brake time (only the 0.7 s start-up of one
    deck): 0.8 s is a guess [I]. Marks: stop and stopped."""
    lead, T = 2 * BEAT, 0.8
    src = programme(rng, 4.0)
    crackle = d.mono(R.render("vinyl", seed=int(rng.integers(1 << 30)), seconds=5.0, wear=0.4)[0])[:len(src)]
    src = src + crackle * (np.sqrt(np.mean(src ** 2)) / (np.sqrt(np.mean(crackle ** 2)) + 1e-12)) * d.db(-22)
    n = secs(T)
    r = np.concatenate([np.ones(secs(lead)), (1.0 - np.linspace(0, 1, n)) ** 1.3])
    y = varispeed(src, r) * speed_gain(r, 0.6, 1.0)
    return d.finish(y, fade_out=0.004, tail_db=None), {"stop": lead, "stopped": (secs(lead) + secs(T)) / SR}


@preset("tape_stop_start", "Cinematic power-down", "cinematic", "transition", level=-19.0, heard="kept",
        use="Power cut, lights going out; long, deep, no music")
def tape_stop_start_powerdown_cinematic(rng):
    """The long film version, 2-3 s with a sub drop: a machine-room drone (saws on A1 up to A4 with a band of hum) run
    down with r = (1 - t/T)^1.5 over 2.6 s by phase accumulation, the low-pass following the speed, a sub sine sliding
    80 to 20 Hz that swells as the drone dies, and a 2.5 s dark room. Wide. Most of the sub is below what a phone plays."""
    T = 2.6
    n = secs(T)
    r = np.concatenate([np.ones(secs(0.25)), (1.0 - np.linspace(0, 1, n)) ** 1.5])
    N = len(r)
    y = sum(d.saw(f * r, phase=rng.random()) * g for f, g in ((55.0, 0.6), (110.0, 0.8), (110.7, 0.6), (164.8, 0.6), (220.0, 0.6), (330.4, 0.4), (440.0, 0.3)))
    y = y + d.sweep(d.noise(N, rng, "pink"), "bp", np.maximum(900.0 * r, 40.0), q=2.0) * 2.0
    y = d.sweep(y, "lp", np.clip(6000.0 * r, 60.0, 6000.0), q=0.9) * speed_gain(r, 0.25)
    sub = d.sine(d.glide(N, 80.0, 20.0)) * d.bell_curve(N, 0.6, 0.22) * 0.7
    out = d.reverb(d.widen(d.fade(y, 0.03, 0.01), rng, 0.5) * 0.5 + d.stereo(sub) * 0.5, t60=2.5, mix=0.3, bright=0.25, seed=3)
    return d.finish(out, fade_in=0.01, fade_out=0.3)


@preset("tape_stop_start", "Tape start", "retro-tech", "transition", level=-20.0, heard="kept",
        use="Video starts up like a tape; with music in it")
def tape_stop_start_start_music(rng):
    """Play pressed: a 15 ms relay thunk, then the made-up music winds up from stopped with r = 1 - (1 - t/T)^2 over 0.6 s
    (quick at first, easing into speed), the low-pass opening with it, then four beats at exactly normal speed. Tape hiss
    and 0.4% wow. The start-up lands on r = 1 with no jump. The sync point is where it reaches speed, 0.6 s in."""
    T, after = 0.6, 4 * BEAT
    src = programme(rng, 5.0)
    src = src + d.hp(d.noise(len(src), rng, "pink"), 3000, 1) * d.db(-22)
    r = np.concatenate([1.0 - (1.0 - np.linspace(0, 1, secs(T))) ** 2, np.ones(secs(after))])
    t = np.arange(len(r)) / SR
    y = dull(varispeed(src, r * (1.0 + 0.004 * np.sin(2 * np.pi * 0.8 * t)), start=BEAT * 1.4), r) * speed_gain(r)
    m = secs(0.05)
    thunk = d.lp(d.noise(m, rng), 700, 2) * d.perc(m, 0.0005, 0.03) * 2.0
    y[:m] += thunk
    return d.finish(d.fade(y, 0, 0.25), fade_in=0.0005, tail_db=None), {"at_speed": T, "start": 0.0}


@preset("tape_stop_start", "Bare tape start", "youtube", "transition", level=-20.0, heard="kept",
        use="Video starts up like a tape; works over any footage")
def tape_stop_start_start_bare(rng):
    """No music: a start-up to put in front of footage that then plays. The mirror of the bare stop: saws on A2, E3 and
    A3 with phase accumulated from f times r(t), r = 1 - (1 - t/T)^2 over 0.4 s, the low-pass opening to 4 kHz, cut dead
    the moment it reaches speed so the clip's own sound takes over on that frame. The sync point is that end, 0.4 s."""
    T = 0.4
    n = secs(T)
    r = 1.0 - (1.0 - np.linspace(0, 1, n)) ** 2
    y = sum(d.saw(np.maximum(f * r, 1.0), phase=rng.random()) * g for f, g in ((110.0, 1.0), (164.8, 0.6), (220.0, 0.7), (221.2, 0.5)))
    y = d.sweep(y, "lp", np.clip(4000.0 * r, 80.0, 4000.0), q=0.9) * speed_gain(r, 0.5)
    return d.finish(y, fade_in=0.004, fade_out=0.003, tail_db=None), {"at_speed": T, "start": 0.0}


@preset("tape_stop_start", "Stop, pause, restart", "youtube", "transition", level=-19.0, heard="kept",
        use="Music stops for a comic pause, then plays on")
def tape_stop_start_stop_then_start(rng):
    """The whole gag in one file: two beats of made-up music, a 350 ms linear stop, 250 ms of nothing, a 300 ms start
    (r = 1 - (1 - t/T)^2) and two more beats at speed. The same resampler and speed-following low-pass as the single
    takes; the music resumes from where the tape stopped, as a real deck would. Marks: stop, stopped, start, at_speed."""
    lead, T1, gap, T2, after = 2 * BEAT, 0.35, 0.25, 0.3, 2 * BEAT
    r = np.concatenate([np.ones(secs(lead)), 1.0 - np.linspace(0, 1, secs(T1)), np.zeros(secs(gap)),
                        1.0 - (1.0 - np.linspace(0, 1, secs(T2))) ** 2, np.ones(secs(after))])
    y = dull(varispeed(programme(rng, 5.0), r), r) * speed_gain(r)
    return d.finish(d.fade(y, 0, 0.2), tail_db=None), {"stop": lead, "stopped": lead + T1, "start": lead + T1 + gap,
                                                       "at_speed": lead + T1 + gap + T2}


# ================================================================ rewind_ff
@preset("rewind_ff", "VHS rewinding", "retro-tech", "foley", level=-21.0, heard="kept", use="A VHS tape rewinding; the machine only, heavy stop")
def rewind_ff_vhs_rewind(rng):
    """The machine, not the programme: a 1.9 s rewind. Motor whine (a saw and its fifth, band-passed 500-2600 Hz) spins
    up in 0.2 s, drifts down from 760 to 520 Hz (rewinding falls in pitch), and brakes; a narrow gear-mesh band tracks the
    motor; reel ticks at about 14 a second follow the motor speed; tape rush; a button clack at the start and the
    auto-stop clunk at the end (noise under 500 Hz plus a 90 Hz body dying in 40 ms). Heavier than the cassette take:
    slower ticks, a falling whine, a longer run and a heavy clunk. The `whir` and `rewind` recipes are a single gliding
    buzz; this has the parts of a mechanism. The sync point is the clunk."""
    T = 1.9
    y = transport(rng, T, 760.0, 520.0, ticks=14.0)
    m = secs(0.03)
    clack = d.bp(d.noise(m, rng), 900, 5000, 2) * d.perc(m, 0.0005, 0.025) * 2.0
    out = d.layer([(d.widen(y, rng, 0.3), 0.04, 0), (clack, 0, -2), (clunk(rng, 1.2), T + 0.04, 0)])
    return d.finish(out, fade_in=0.0005, fade_out=0.03), {"stop": T + 0.04}


@preset("rewind_ff", "Cassette fast-forward", "retro-tech", "foley", level=-22.0, heard="kept",
        use="A cassette fast-forwarding; the machine only, light and rising")
def rewind_ff_cassette_ff(rng):
    """A lighter, quicker machine going the other way: 1.2 s, motor whine rising 620 to 980 Hz (fast-forward rises),
    faster reel ticks (22 a second), a small plastic clack to end instead of a heavy clunk. The same transport as the VHS
    take with a cassette's weight. Every frequency is a guess [I]. The sync point is the clack."""
    T = 1.2
    y = d.hp(transport(rng, T, 620.0, 980.0, ticks=22.0, spin=0.15, brake=0.06), 300, 2)
    m = secs(0.03)
    clack = d.bp(d.noise(m, rng), 900, 5000, 2) * d.perc(m, 0.0005, 0.025) * 2.0
    out = d.layer([(d.widen(y, rng, 0.3), 0.03, 0), (clack, 0, -2), (clunk(rng, 0.3), T + 0.03, 0)])
    return d.finish(out, fade_in=0.0005, fade_out=0.03), {"stop": T + 0.03}


@preset("rewind_ff", "Squeaky rewind", "retro-tech", "transition", level=-21.0, heard="kept",
        use="Rewinding the video; music squeaks backwards over the whir")
def rewind_ff_review_chatter(rng):
    """The 'chipmunk' rewind, with the head still on the tape (a deck's cue/review): the made-up music read backwards,
    speed winding from 0 to -9x in 0.2 s, held with an 11 Hz reel flutter of 6%, braked at 1.1 s, then the stop clunk.
    9x is 38 semitones up, the top of the 3x-9x picture-search range in VCR manuals [S], so the music turns to squeaks.
    Band-limited to 10 kHz (VHS linear audio), the transport whir under it 9 dB down; the squeal's level against the
    whir is a guess [I]. The source is pre-filtered per octave of speed so it does not alias."""
    T = 1.15
    r = -path((0, 0), (0.2, 9.0), (1.05, 9.0), (T, 0.0))
    t = np.arange(len(r)) / SR
    r = r * (1.0 + 0.06 * np.sin(2 * np.pi * 11.0 * t))
    y = d.lp(varispeed(programme(rng, 6.4), r, start=3.0, wrap=True), 10000, 2) * np.clip(np.abs(r) / 2.0, 0, 1)
    whir = transport(rng, T, 700.0, 480.0, ticks=16.0)
    out = d.layer([(y, 0, 0), (whir * (np.sqrt(np.mean(y ** 2)) / np.sqrt(np.mean(whir ** 2))), 0, -9), (clunk(rng), T, -3)])
    return d.finish(out, fade_in=0.003, fade_out=0.03), {"stop": T}


@preset("rewind_ff", "Skip ahead", "youtube", "transition", level=-20.0, heard="kept",
        use="Skipping ahead in time; music races forward, then plays")
def rewind_ff_skip_ahead(rng):
    """A time skip: one beat of made-up music at normal speed, a ramp to 7x in 120 ms (about the search speed Toshiba's
    VCR manual gives [S]), half a second of squealing fast-forward, back to 1x in 100 ms and two more beats. One
    continuous read through the resampler, so the music really is further along when it lands. No mechanism noise. The
    sync point is the landing (resume); `fast` is where the ramp starts."""
    a, b = BEAT, BEAT + 0.75
    r = path((0, 1), (a, 1), (a + 0.12, 7.0), (b - 0.1, 7.0), (b, 1), (b + 2 * BEAT, 1))
    y = d.lp(varispeed(programme(rng, 6.4), r, wrap=True), 11000, 2)
    return d.finish(d.fade(y, 0, 0.2), tail_db=None), {"resume": b, "fast": a}


@preset("rewind_ff", "Go back", "youtube", "transition", level=-20.0, heard="kept",
        use="'Let's see that again'; music rewinds, then replays")
def rewind_ff_go_back(rng):
    """'Let's see that again': one beat of made-up music, then the speed flips to -6x within 20 ms and the music runs
    backwards for 0.45 s under a falling whir (a 900 to 300 Hz saw, band-passed), then flips to +1x and plays two beats
    from 2.7 s earlier. A tick marks the landing, the sync point (play). Unlike the `rewind` recipe (a whir alone), the
    programme itself is heard reversing."""
    a, b = BEAT, BEAT + 0.45
    r = path((0, 1), (a, 1), (a + 0.02, -6.0), (b - 0.02, -6.0), (b, 1), (b + 2 * BEAT, 1), smooth=0.002)
    y = d.lp(varispeed(programme(rng, 6.4), r, start=3.3, wrap=True), 11000, 2)
    n = secs(0.45)
    f = d.glide(n, 900, 300)
    whir = d.bp(d.saw(f) * 0.6 + d.saw(f * 1.498) * 0.3, 500, 2600, 2) * d.fade(np.ones(n), 0.02, 0.03) * 0.25
    m = secs(0.012)
    tick = d.bp(d.noise(m, rng), 1500, 6000, 2) * d.perc(m, 0.0003, 0.012) * 1.5
    out = d.layer([(d.fade(y, 0, 0.2), 0, 0), (whir, a, 0), (tick, b, 0)])
    return d.finish(out, tail_db=None), {"play": b, "rewind": a}


@preset("rewind_ff", "Bare rewind", "youtube", "transition", level=-20.0, heard="kept",
        use="Rewinding back in time; works over any footage")
def rewind_ff_bare_babble(rng):
    """Works over any footage: a falling whir (a saw 900 to 180 Hz, band-passed 600-2500 Hz, with ticks whose rate falls
    with it) and, 6 dB under it, speech-like chatter: 25-60 ms vowel grains (a saw through three formants) at about 20 a
    second, pitch and formants scaled by a speed that falls from 7x to 3x, every grain reversed so it swells and cuts
    like backwards talk. The stop clunk at 0.75 s is the sync point."""
    T = 0.75
    n = secs(T)
    f = d.glide(n, 900, 180)
    frac = (np.cumsum(16.0 * f / f.mean()) / SR) % 1.0
    whir = d.bp(d.saw(f) * 0.6 + d.saw(f * 1.498) * 0.3, 600, 2500, 2) + d.hp(d.noise(n, rng), 2000, 2) * np.exp(-frac * 9.0) * 1.2
    whir = d.fade(whir, 0.02, 0.02)
    chat = babble(rng, T, lambda t: 7.0 - 4.0 * t / T, rate=20.0, backwards=True)
    chat = chat * (np.sqrt(np.mean(whir ** 2)) / (np.sqrt(np.mean(chat ** 2)) + 1e-12))
    out = d.layer([(whir, 0, 0), (d.fade(chat, 0.005, 0.01), 0, -6), (clunk(rng, 0.8), T, 3)])
    return d.finish(out, fade_in=0.003, fade_out=0.03), {"stop": T}


# ================================================================ slowmo_down
def _slow_top(r):
    """Low-pass for slowed music: 8 kHz times the speed while slow, opening fully as it nears normal speed."""
    return np.clip(8000.0 * r + 12000.0 * np.clip((r - 0.8) / 0.2, 0.0, 1.0), 100.0, 20000.0)


@preset("slowmo_down", "Bare slow-mo drop", "youtube", "transition", level=-19.0, heard="kept",
        use="Dropping into slow motion; works over any footage")
def slowmo_down_bwoom_bare(rng):
    """Works over any footage, from the frame the picture slows: a short bright burst (band-passed noise, a 400 Hz
    triangle and saws at 600 and 800 Hz, half a second) read through the resampler at a speed that falls from 1 to 0.3
    with a 0.18 s time constant (an octave down after 220 ms, 21 semitones at rest; slow motion is usually 0.25-0.5x [I]);
    a low-pass at 8 kHz times the speed darkens it; under it a sine slides 120 to 40 Hz and swells in 6 dB down (the low
    end an audience expects in slow motion, per Brad Meyer's article [S]). Dry, 0.9 s."""
    m = secs(0.6)
    src = (d.bp(d.noise(m, rng, "pink"), 300, 6000, 2) * 1.8 + d.triangle(400.0, m) + 0.5 * d.saw(600.0, m) + 0.35 * d.saw(800.0, m)) \
        * d.perc(m, 0.002, 1.2)
    n = secs(0.9)
    t = np.arange(n) / SR
    r = 0.3 + 0.7 * np.exp(-t / 0.18)                         # lands 21 semitones down and stays: a pure exp(-t) sank below hearing
    y = dull(varispeed(src, r), r, 8000.0) * np.exp(-t / 0.5)
    sub = d.sine(d.glide(n, 120.0, 40.0, 0.7)) * d.bell_curve(n, 0.3, 0.2, skew=1.6) * np.sqrt(np.mean(y ** 2)) * 1.4 * d.db(-6)
    return d.finish(y + sub, fade_in=0.001, fade_out=0.1)


@preset("slowmo_down", "Music goes slow", "youtube", "transition", level=-20.0, heard="kept",
        use="Music drops into slow motion and stays slow")
def slowmo_down_music_hold(rng):
    """Slow music, not a stop: two beats of made-up music, then the speed glides (evenly in pitch) from 1 to 0.4 over
    0.5 s, 16 semitones down, past the 'at least an octave' of Meyer's article [S], and holds there for 1.6 s: the tempo
    is audibly 2.5 times slower. Low-pass at 8 kHz times the speed (3.2 kHz once slow); a low whoosh covers the change.
    The sync point is where the slowing starts."""
    lead, T, hold = 2 * BEAT, 0.5, 1.6
    r = np.concatenate([np.ones(secs(lead)), d.glide(secs(T), 1.0, 0.4), np.full(secs(hold), 0.4)])
    y = d.sweep(varispeed(programme(rng, 4.0), r), "lp", _slow_top(r), q=0.707)
    w = secs(0.7)
    woosh = d.sweep(d.noise(w, rng, "brown"), "lp", d.glide(w, 600, 90), q=0.8) * d.bell_curve(w, 0.3, 0.2, skew=1.5)
    woosh = woosh * (np.max(np.abs(y)) / np.max(np.abs(woosh))) * 0.5
    out = d.layer([(d.fade(y, 0, 0.35), 0, 0), (woosh, lead - 0.1, 0)])
    return d.finish(out, tail_db=None), {"slow": lead}


@preset("slowmo_down", "Bare speed-up", "youtube", "transition", level=-20.0, heard="kept",
        use="Slow motion snaps back to speed; works over any footage")
def slowmo_down_ramp_up_bare(rng):
    """The other half of a speed ramp, over any footage: pink noise and a soft A major chord (saws on A3, C#4, E4) read at
    a speed that goes 0.4, 1.6, 1.0 in 0.42 s (an overshoot; its timings are a guess [I]), with a band-pass rising 300 to
    4000 Hz and a short click on the frame the picture is back at speed, which is the sync point."""
    T = 0.42
    r = path((0, 0.4), (T * 0.7, 1.6), (T, 1.0))
    n = len(r)
    m = secs(1.0)
    src = d.noise(m, rng, "pink") * 2.0 + sum(d.saw(f, m, phase=rng.random()) for f in (220.0, 277.2, 329.6)) * 0.35
    y = d.sweep(varispeed(src, r), "bp", d.glide(n, 300, 4000), q=1.2) * d.line(n, 0.05, 1.0, 1.6)
    k = secs(0.012)
    click = d.bp(d.noise(k, rng), 1500, 7000, 2) * d.perc(k, 0.0003, 0.012) * np.max(np.abs(y)) * 2.0
    return d.finish(d.layer([(y, 0, 0), (click, T, 0)]), fade_in=0.01, fade_out=0.01), {"at_speed": T, "start": 0.0}


@preset("slowmo_down", "Music slows, then recovers", "youtube", "transition", level=-20.0, heard="kept",
        use="Into slow motion and back out; with music in it")
def slowmo_down_music_round_trip(rng):
    """A whole speed ramp on made-up music: two beats at speed, a 0.4 s glide down to 0.4x, 1.1 s slow, then 0.3 s back
    up overshooting to 1.25x before settling at 1x for two beats. One continuous read through the resampler with the
    low-pass following the speed, so the brightness returns with the tempo. Marks: slow (the sync point) and back."""
    lead, T1, hold, T2 = 2 * BEAT, 0.4, 1.1, 0.3
    a = lead + T1 + hold
    r = np.concatenate([np.ones(secs(lead)), d.glide(secs(T1), 1.0, 0.4), np.full(secs(hold), 0.4),
                        path((0, 0.4), (T2 * 0.75, 1.25), (T2, 1.0)), np.ones(secs(2 * BEAT))])
    y = d.sweep(varispeed(programme(rng, 5.0), r), "lp", _slow_top(r), q=0.707)
    return d.finish(d.fade(y, 0, 0.2), tail_db=None), {"slow": lead, "back": a + T2}


@preset("slowmo_down", "Cinematic slow-mo drop", "cinematic", "transition", level=-19.0, heard="kept",
        use="An epic slow-motion moment in a trailer; deep, long tail")
def slowmo_down_cinematic_drop(rng):
    """The film version, with a room and a sub drop: a quarter-second low whoosh leads in, then a wide chord (D minor
    saws) with a noise burst is pitched down through the resampler at a speed that falls from 1 to 0.25 (two octaves,
    time constant 0.3 s), the low-pass following the speed, over a sub sine sinking 60 to 25 Hz, into a dark 2.2 s room.
    The sync point is the drop, 0.25 s in."""
    pre = 0.25
    m = secs(1.4)
    src = sum(d.saw(f * c, m, phase=rng.random()) for f in (293.7, 349.2, 440.0, 587.3, 880.0) for c in (0.995, 1.005)) * 0.2
    src = (d.lp(src, 5000, 2) + d.noise(m, rng, "pink") * d.perc(m, 0.002, 0.5) * 1.5) * d.perc(m, 0.004, 2.5)
    n = secs(1.6)
    t = np.arange(n) / SR
    r = 0.25 + 0.75 * np.exp(-t / 0.3)                        # settles two octaves down, the deep end of slow motion
    y = dull(varispeed(src, r), r, 9000.0) * np.exp(-t / 0.9)
    sub = d.sine(d.glide(n, 60.0, 25.0, 0.7)) * d.bell_curve(n, 0.25, 0.2, skew=2.0) * np.max(np.abs(y)) * 0.2
    w = secs(pre + 0.1)
    woosh = d.sweep(d.noise(w, rng, "pink"), "lp", d.glide(w, 150, 1200), q=0.8) * np.linspace(0, 1, w) ** 2
    woosh[-secs(0.1):] *= np.linspace(1, 0, secs(0.1))
    woosh = woosh * (np.max(np.abs(y)) / np.max(np.abs(woosh))) * 0.35
    out = d.layer([(d.widen(woosh, rng, 0.6), 0, 0), (d.widen(y, rng, 0.5), pre, 0), (sub, pre, 0)])
    return d.finish(d.reverb(out, t60=2.2, mix=0.28, bright=0.2, seed=5), fade_in=0.01, fade_out=0.4), {"drop": pre}


# ================================================================ bleep
# The standard censor tone is a 1 kHz sine (the test-tone generator on broadcast desks [S: Wikipedia, 99% Invisible]),
# here with 3 ms raised-cosine edges so it neither clicks nor softens. No length standard exists: trim or stretch a
# bleep to the word in the edit.
@preset("bleep", "Bleep, short", "youtube", "signal", level=-18.0, heard="kept", use="Bleeping out one short word")
def bleep_1k_short(rng):
    """The 1 kHz censor tone with 3 ms edges, 0.22 s: one syllable (150-300 ms a syllable [I])."""
    return d.finish(tone1k(0.22), fade_in=0, fade_out=0, tail_db=None)


@preset("bleep", "Bleep, medium", "youtube", "signal", level=-18.0, heard="kept", use="Bleeping out a swear word; the usual length")
def bleep_1k_medium(rng):
    """The 1 kHz censor tone with 3 ms edges, 0.45 s: an ordinary word (300-600 ms [I]). The default length."""
    return d.finish(tone1k(0.45), fade_in=0, fade_out=0, tail_db=None)


@preset("bleep", "Bleep, long", "youtube", "signal", level=-18.0, heard="kept", use="Bleeping a whole phrase, or a long comic bleep")
def bleep_1k_long(rng):
    """The 1 kHz censor tone with 3 ms edges, 1.0 s: a phrase, or the held bleep that is itself the joke."""
    return d.finish(tone1k(1.0), fade_in=0, fade_out=0, tail_db=None)


@preset("bleep", "Old TV bleep", "retro-tech", "signal", level=-18.0, heard="kept", use="Bleeping a word with an old-TV feel; slightly gritty")
def bleep_broadcast(rng):
    """The old-television feel: 1 kHz with a third harmonic 26 dB down, lightly saturated, band-limited to 400-4000 Hz
    like a telephone-grade programme line, 2 ms edges, over a faint hiss that starts and stops with the tone. 0.5 s. The
    harmonic level and the band are a guess [I]."""
    n = secs(0.5)
    x = d.saturate(d.sine(1000.0, n) + d.db(-26) * d.sine(3000.0, n), 1.4) + d.noise(n, rng, "pink") * d.db(-30)
    return d.finish(d.fade(d.bp(x, 400, 4000, 2), 0.002, 0.002), fade_in=0, fade_out=0, tail_db=None)


@preset("bleep", "Bleeped rant", "youtube", "signal", level=-18.0, heard="kept", use="Censoring a rant full of swearing; six quick bleeps")
def bleep_stutter(rng):
    """Six 1 kHz bleeps with the rhythm of someone swearing a sentence: 90, 70, 160, 80, 80 and 300 ms with 45-70 ms
    gaps, each with 3 ms edges. The rhythm is invented [I]. Every bleep's start is a mark, so words on screen can be cut
    to them."""
    durs, gaps = (0.09, 0.07, 0.16, 0.08, 0.08, 0.30), (0.05, 0.045, 0.07, 0.045, 0.06)
    parts, marks, t = [], {}, 0.0
    for k, du in enumerate(durs):
        parts.append((tone1k(du), t, 0))
        marks[f"bleep{k + 1}"] = t
        t += du + (gaps[k] if k < len(gaps) else 0.0)
    return d.finish(d.layer(parts), fade_in=0, fade_out=0, tail_db=None), marks
