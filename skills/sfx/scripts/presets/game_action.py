"""Game action: lasers and blasters, taking damage, power-ups, charge-and-release shots, low-health warnings and dialogue
blips, each made again in each world.

Every world here has one set of helpers at the top that all its presets go through, so the takes of one world sound
like one machine:

  8-bit   the NES and Game Boy sound chips: pulse at 12.5/25/50 %, a 4-bit staircase triangle, shift-register noise in
          its long and short modes, 4-bit volume, every change on a 1/60 s frame (or the chip's own sweep clock), no room
  16-bit  SNES (looped single-cycle "samples" with real envelopes, everything at 32 kHz with a soft top, the console's
          echo with a filter in its feedback path) or Mega Drive (4-operator FM through a coarse, gritty converter)
  arcade  modern layering with sfx_dsp, plus sci-fi, cartoon, cinematic, fantasy, horror and ui where they are natural

These helpers are a different design from the shared world toolkits (`sfx_chip`, `sfx_snes`, `sfx_megadrive`): they
drive each chip with per-frame register tables (period, duty, volume) and the chips' own sweep units, where the toolkits
play note lists. Every preset here depends on their exact arithmetic, so they stay here.

In the notes on how each is made, [S] marks a value a published source states, [C] one computed from sourced numbers,
[K] something remembered and not checked, and [I] a guess.
"""
import math

import numpy as np
from scipy import signal

import sfx_dsp as d
from sfx_dsp import SR, secs
from sfx_presets import preset, sound

sound("laser", "Laser, blaster")
sound("take_damage", "Take damage")
sound("power_up", "Power-up")
sound("charge_release", "Charge and release")
sound("health_low", "Health low")
sound("text_blip", "Dialogue blip")

# ================================================================ helpers: the 8-bit machine
FRAME = SR // 60                # one video frame, the rate a game's sound driver runs at
HALF = SR // 120                # the NES sweep unit's clock
GB64 = SR // 64                 # the Game Boy envelope clock
GB128 = SR // 128               # the Game Boy sweep clock
CPU = 1789773.0                 # NES CPU clock, from which every pitch is divided
NCLK = np.array([447443, 223722, 111861, 55930, 27965, 18644, 13983, 11186, 8860, 7046, 4710, 3523, 2349, 1762, 880, 440], dtype=float)


def hz(midi):
    """The pitch of a MIDI note number in Hz (69 is A4). Not `sfx_notes.hz`, which takes note names."""
    return 440.0 * 2.0 ** ((np.asarray(midi, dtype=float) - 69.0) / 12.0)


def nes_hz(f):
    """The nearest pitch an NES pulse channel can play (11-bit period), so chip takes are out of tune the way the chip is."""
    t = np.clip(np.round(CPU / (16.0 * np.asarray(f, dtype=float)) - 1.0), 8, 2047)
    return CPU / (16.0 * (t + 1.0))


def tri_hz(f):
    """The nearest pitch of the NES triangle (same period register, one octave lower than a pulse)."""
    t = np.clip(np.round(CPU / (32.0 * np.asarray(f, dtype=float)) - 1.0), 2, 2047)
    return CPU / (32.0 * (t + 1.0))


def step(vals, hold=1, tick=FRAME):
    """The per-frame stepper: a table of values, each held for `hold` ticks, as a per-sample control."""
    vals = np.asarray(vals, dtype=float)
    return np.repeat(vals, np.asarray(hold, dtype=int) * tick)


def _fit(v, n, fill=None):
    """A control cut or padded to n samples (padded with its last value, or with `fill`)."""
    v = np.asarray(v, dtype=float)
    if v.ndim == 0:
        return np.full(n, float(v))
    if len(v) >= n:
        return v[:n]
    return np.concatenate([v, np.full(n - len(v), v[-1] if fill is None else fill)])


def pulse(f, vol, duty=0.25):
    """A chip pulse channel: per-sample pitch, 0-15 volume and duty. One-sided like the chip's output (0 or the volume)."""
    f = np.asarray(f, dtype=float)
    n = len(f)
    return (d.square(f, width=_fit(duty, n)) * 0.5 + 0.5) * _fit(vol, n, 0.0) / 15.0


_TRI_SEQ = np.concatenate([np.arange(15, -1, -1), np.arange(0, 16)]) / 15.0


def tri(f, n=None):
    """The NES triangle: a 32-step, 4-bit staircase with no volume control. Where f is 0 it halts and holds its level, as the chip does."""
    f = _fit(f, n if n is not None else len(f), 0.0)
    ph = np.cumsum(np.repeat(f, 4)) / (4.0 * SR) + 15.0 / 32.0        # starts at the bottom of the staircase
    y = _TRI_SEQ[(np.floor(ph * 32.0).astype(int)) % 32]
    return signal.resample_poly(y, 1, 4)[:len(f)]                     # made at 4x so the stair edges do not fold back


def _lfsr(kind):
    """One full cycle of a chip's noise shift register as 0/1: NES long (32767), NES short (93), Game Boy 7-bit (127)."""
    bits, tap = (7, 1) if kind == "gb7" else (15, 6 if kind == "short" else 1)
    r, out = 1, []
    while True:
        fb = (r ^ (r >> tap)) & 1
        r = (r >> 1) | (fb << (bits - 1))
        out.append(r & 1)
        if r == 1:
            return np.array(out, dtype=float)


_SEQ = {k: _lfsr(k) for k in ("long", "short", "gb7")}


def lfsr_noise(clock, vol, kind="long"):
    """The chip noise channel: a shift register stepped `clock` times a second. "short" and "gb7" repeat so fast they buzz at a pitch."""
    clock = np.asarray(clock, dtype=float)
    n = len(clock)
    seq = _SEQ[kind]
    pos = np.floor(np.cumsum(np.repeat(clock, 8)) / (8.0 * SR)).astype(np.int64)
    y = seq[pos % len(seq)].reshape(n, 8).mean(axis=1)                # averaged from 8x, as the console's output filter would
    return y * _fit(vol, n, 0.0) / 15.0


def nes_sweep(t0, shift, ticks, every=1, down=True):
    """The NES sweep unit: every `every` half-frames the period changes by itself >> shift. Returns Hz per half-frame until it mutes."""
    t, out = int(t0), []
    for i in range(ticks):
        out.append(t)
        if (i + 1) % every == 0:
            t = t + (t >> shift) if down else t - (t >> shift)
            if t > 0x7FF or t < 8:                                     # the chip silences the channel here
                break
    return CPU / (16.0 * (np.array(out, dtype=float) + 1.0))


def gb_sweep(x0, shift, ticks, down=True):
    """The Game Boy sweep: every tick the 11-bit period value x changes by x >> shift. Returns Hz per tick (128 Hz clock)."""
    x, out = int(x0), []
    for _ in range(ticks):
        out.append(x)
        x = x - (x >> shift) if down else x + (x >> shift)
        if x > 2047 or x < 1:
            break
    return 131072.0 / (2048.0 - np.array(out, dtype=float))


def chip_mix(*parts):
    """Sum chip channels (signal, gain) to one mono line, as long as the longest."""
    n = max(len(p) for p, _ in parts)
    return sum(d.pad_to(p, n) * g for p, g in parts)


def chip_out(x):
    """The console's output stage: a 90 Hz first-order high-pass (which is what removes the one-sided offset) and a gentle 14 kHz top. Mono, dry."""
    x = signal.lfilter(*signal.butter(1, 90.0, "highpass", fs=SR), x)
    return signal.lfilter(*signal.butter(1, 14000.0, fs=SR), x)


def vol_ramp(a, b, k):
    """A 4-bit volume table from a to b over k frames."""
    return np.round(np.linspace(a, b, k))


# ================================================================ helpers: the 16-bit machines
SOFTSQ = [1, 0, 0.33, 0, 0.2, 0, 0.12, 0, 0.06]
STRINGS = [1.0 / k for k in range(1, 15)]
FLUTE = [1, 0.35, 0.12, 0.05]
BRASS = [1, 0.8, 0.7, 0.5, 0.4, 0.28, 0.2, 0.14, 0.1, 0.07]
HOLLOW = [1, 0.1, 0.5, 0.05, 0.25, 0.03, 0.1]


def cycle(f, harm, n=None):
    """A looped single-cycle sample played at any pitch (what a SNES instrument's sustain is): fixed harmonic levels."""
    f = _fit(f, n if n is not None else len(f))
    ph = 2 * np.pi * np.cumsum(f) / SR
    y = np.zeros(len(f))
    for k, a in enumerate(harm, start=1):
        if a:
            y += a * np.sin(k * ph) * (k * f < 15000.0)
    return y / max(sum(abs(a) for a in harm), 1e-9) * 2.0


def snes_colour(x):
    """Everything a SNES plays comes out at 32 kHz through a soft interpolation filter: nothing above 16 kHz and a gentle slope from about 9 kHz."""
    xs = d.stereo(x)
    y = signal.resample_poly(xs, 2, 3, axis=0)
    y = signal.lfilter(*signal.butter(1, 9000.0, fs=32000), y, axis=0)
    return signal.resample_poly(y, 3, 2, axis=0)[:len(xs)]


def snes_echo(x, edl=6, fb=0.4, mix=0.4, fir_hz=3500.0):
    """The SNES echo: a delay of edl x 16 ms (1 to 15) whose feedback path runs through a low-pass, so each repeat is duller."""
    xs = d.stereo(x)
    D = secs(edl * 0.016)
    reps = min(12, int(math.ceil(math.log(0.003) / math.log(max(abs(fb), 0.05)))))
    xs = d.pad_to(xs, len(xs) + D * (reps + 1))
    sos = signal.butter(2, fir_hz, fs=SR, output="sos")
    zi = np.zeros((sos.shape[0], 2, 2))
    prev, wet = np.zeros((D, 2)), np.zeros_like(xs)
    for i in range(0, len(xs), D):                                    # a block is one delay long, so the loop is exact
        blk = xs[i:i + D]
        e, zi = signal.sosfilt(sos, prev[:len(blk)], axis=0, zi=zi)
        wet[i:i + len(blk)] = e
        prev = d.pad_to(blk + fb * e, D)
    return xs + mix * wet


def snes(x, edl=0, fb=0.4, mix=0.4):
    return snes_colour(snes_echo(x, edl, fb, mix) if edl else x)


def fm4(f, ops, alg=0, fb=0.0):
    """Four-operator FM in the Mega Drive's shape. ops = 4 x (multiple, level, envelope); level is the output level of a
    carrier and the bend in radians of a modulator. fb is operator 1 feeding itself (grit, up to noise).
    alg 0: 1>2>3>4.  alg 4: (1>2) + (3>4).  alg 5: 1 bends 2, 3 and 4.  alg 7: all four sound.  (Wiring from memory of the chip manual [K].)"""
    f = np.asarray(f, dtype=float)
    n = len(f)
    base = 2 * np.pi * np.cumsum(f) / SR
    ph = [base * m for m, _, _ in ops]
    e = [_fit(lv, n) * _fit(env, n, 0.0) for _, lv, env in ops]
    if fb > 0:
        p1, e1, o1 = ph[0].tolist(), e[0].tolist(), [0.0] * n
        a = b = 0.0
        for i in range(n):
            v = e1[i] * math.sin(p1[i] + fb * (a + b) * 0.5)
            b, a = a, v
            o1[i] = v
        o1 = np.array(o1)
    else:
        o1 = e[0] * np.sin(ph[0])
    if alg == 0:
        return e[3] * np.sin(ph[3] + e[2] * np.sin(ph[2] + e[1] * np.sin(ph[1] + o1)))
    if alg == 4:
        return e[1] * np.sin(ph[1] + o1) + e[3] * np.sin(ph[3] + e[2] * np.sin(ph[2]))
    if alg == 5:
        return sum(e[k] * np.sin(ph[k] + o1) for k in (1, 2, 3))
    if alg == 7:
        return o1 + sum(e[k] * np.sin(ph[k]) for k in (1, 2, 3))
    raise ValueError("alg must be 0, 4, 5 or 7")


def md_colour(x, lp_hz=4500.0):
    """The Mega Drive's converter: 9-bit steps with a small jump where the wave crosses zero (which is what makes quiet
    tails gritty), then the console's dull first-order output filter. Mono."""
    y = d.mono(x)
    y = y / (np.max(np.abs(y)) + 1e-12)
    q = np.round(y * 255.0) / 255.0
    q = q - (q < 0) * (3.0 / 255.0)
    return signal.lfilter(*signal.butter(1, lp_hz, fs=SR), q)


def psg_noise(n, rng, vols, tick=FRAME):
    """The Mega Drive's second chip: white noise with 16 volume steps of 2 dB each."""
    v = _fit(step(vols, tick=tick), n, 15.0)                          # here 0 is loudest and 15 is silent, as on the chip
    return np.sign(rng.standard_normal(n)) * np.where(v >= 15, 0.0, 10.0 ** (-v * 2.0 / 20.0))


# ================================================================ helpers: general
def flanger(x, rate=0.3, lo=0.001, hi=0.004, mix=0.7, spread=0.25):
    """A copy delayed by a few slowly changing milliseconds, mixed back: moving comb notches (the jet-plane sweep). Returns stereo."""
    m = d.mono(x)
    n = len(m)
    t, idx = np.arange(n) / SR, np.arange(n)
    out = []
    for c in range(2):
        dl = (lo + (hi - lo) * (0.5 + 0.5 * np.sin(2 * np.pi * (rate * t + c * spread)))) * SR
        out.append(m + mix * np.interp(idx - dl, idx, m, left=0.0))
    return np.stack(out, axis=1)


def wobble(n, rng, rate=20.0, depth=0.03):
    """A slow random wander around 1, for unstable pitch or level."""
    w = d.lp(rng.standard_normal(n + SR // 10), rate, 2)[SR // 10:]
    return 1.0 + depth * w / (np.std(w) + 1e-12)


def wire_strike(seconds, t0=0.25, knee=300.0, bounces=3, loss=0.5, top=9000.0):
    """A hammer blow heard along a long stiff wire. Stiffness makes high frequencies travel faster, so each arrival is a
    falling chirp, and each reflection (it has gone 3x, 5x as far) is a longer one. t0 = travel time of the lowest
    frequencies; knee = the frequency above which stiffness beats tension. Built in the frequency domain from the
    stiff-string dispersion law w^2 = c^2 k^2 (1 + a k^2)."""
    n = secs(seconds)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    u = f / knee
    kl = 2 * np.pi * knee * t0 * np.sqrt((np.sqrt(1.0 + 4.0 * u * u) - 1.0) / 2.0)    # phase for one length of wire
    H = np.zeros(len(f), dtype=complex)
    for b in range(bounces):
        m = 2 * b + 1
        H += (-loss) ** b * np.exp(-1j * kl * m) * np.exp(-(f / top) * 0.6 * m)       # highs are lost on the way
    blow = np.exp(-(f / top) ** 2) * (f / (f + 150.0))                                # a short hammer pulse, no thump
    return np.fft.irfft(H * blow, n)


def cycles(one, count, fx=None):
    """A loop made of identical cycles: tile it with one spare cycle each side, run the effects, keep the middle. The
    kept part is in steady state, so the loop point is exactly like every other cycle boundary inside it."""
    one = d.stereo(one)
    x = np.tile(one, (count + 2, 1))
    if fx is not None:
        x = d.stereo(fx(x))[:len(x)]
    return x[len(one):len(one) * (count + 1)]


def as_loop(x):
    return d.finish(x, tail_db=None, fade_in=0, fade_out=0, dc=False)


def circ_band(x, lo, hi):
    """Band-limit a noise so that it still joins end to start (the filter wraps around)."""
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1.0 / SR)
    return np.fft.irfft(X * ((f >= lo) & (f <= hi)), len(x))


def unit(x):
    """Peak at 1, so layer gains mean what they say."""
    return x / (np.max(np.abs(x)) + 1e-12)


def tone_burst(f, seconds, attack=0.002, t60=0.1, harm=(1.0,)):
    n = secs(seconds)
    return cycle(np.full(n, float(f)), list(harm)) * d.perc(n, attack, t60)


# ================================================================ laser
@preset("laser", "8-bit pew", "8-bit", "feedback", level=-22.0, heard="kept",
        use="Player shoots, 8-bit; the classic thin zap")
def laser_8bit_pew(rng):
    """One NES pulse channel. The pitch fall is the chip's sweep unit [S]: period 52 (about 2.1 kHz) grows by itself>>3
    every 1/120 s, which is 2 semitones a step, about 20 octaves a second (inside sfxr's laser range [C]). Duty flips
    from 12.5 to 25 % after 3 frames, 4-bit volume falls over 12 frames."""
    f = step(nes_sweep(52, 3, 24), tick=HALF)
    x = pulse(f, step([15, 15, 14, 12, 11, 9, 8, 6, 5, 4, 2, 1]), step([0.125] * 3 + [0.25] * 9))
    return d.finish(chip_out(x))


@preset("laser", "8-bit blaster", "8-bit", "feedback", level=-20.0, heard="kept",
        use="Player shoots, 8-bit; heavier, with a low thump")
def laser_8bit_blaster(rng):
    """NES: a 50 % pulse from about 700 Hz swept down a major third per frame until the chip mutes it, the noise channel
    stepping down through its rates (index 4 to 15) about one per frame, and the triangle stepping from 220 to 49 Hz
    underneath as the thump [I from the chip facts]."""
    p = pulse(step(nes_sweep(159, 2, 32, every=2), tick=HALF), step([15, 15, 15, 14, 13, 12, 10, 9, 7, 6, 4, 2]), 0.5)
    nz = lfsr_noise(step(NCLK[[4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 13, 14, 14, 15]]), step([15, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1]))
    t = tri(step(tri_hz([220, 196, 165, 139, 110, 92, 73, 62, 55, 49])), len(nz))
    return d.finish(chip_out(chip_mix((p, 1.0), (nz, 0.8), (t, 0.9))))


@preset("laser", "8-bit rapid fire", "8-bit", "feedback", level=-22.0, heard="kept",
        use="Rapid fire, five quick shots, 8-bit")
def laser_8bit_burst(rng):
    """Five pews on one pulse channel, 5 frames apart (12 a second). Each new shot cuts the last one off, as one channel
    must, and starts from a slightly different period (52, 56, 50, 58, 52) so they are not identical; the last one rings
    out."""
    fs, vs = [], []
    for i, t0 in enumerate([52, 56, 50, 58, 52]):
        k = 12 if i == 4 else 5
        f = step(nes_sweep(t0, 3, 2 * k), tick=HALF)
        fs.append(f)
        vs.append(_fit(step([15, 14, 12, 10, 8] if i < 4 else [15, 15, 14, 12, 11, 9, 8, 6, 5, 4, 2, 1]), len(f), 0.0))
    return d.finish(chip_out(pulse(np.concatenate(fs), np.concatenate(vs), 0.125)))


@preset("laser", "Game Boy plasma shot", "8-bit", "feedback", level=-20.0, heard="kept",
        use="Big or charged shot, 8-bit handheld; longer, buzzy")
def laser_8bit_gb_plasma(rng):
    """Game Boy registers [S]: two pulse channels on the hardware sweep (period value shrinking by itself>>7 every
    1/128 s, so the fall is fast at first and then slow), a few period steps apart so they beat, volume envelopes
    stepping on the 64 Hz clock, and the noise channel in its 7-bit mode, which buzzes at a pitch that drops an octave
    every 4 ticks."""
    f1 = step(gb_sweep(1985, 7, 48), tick=GB128)
    f2 = step(gb_sweep(1979, 7, 48), tick=GB128)
    v = step(np.arange(15, 0, -1), 2, GB64)
    p1, p2 = pulse(f1, v, 0.5), pulse(f2, v, 0.25)
    nz = lfsr_noise(step(262144.0 / (4 * 2.0 ** np.repeat([2, 3, 4, 5], 4)), tick=GB128), step(np.arange(12, 0, -1), 1, GB64), "gb7")
    return d.finish(chip_out(chip_mix((p1, 0.8), (p2, 0.6), (nz, 0.7))))


@preset("laser", "Mega Drive zap", "16-bit", "feedback", level=-21.0, heard="kept",
        use="Player shoots, 16-bit Mega Drive; gritty and metallic")
def laser_16bit_fm(rng):
    """Four FM operators in a chain: high-multiple modulators (x7 with self-feedback, x3) whose levels die in 60 to
    120 ms, so it starts as a harsh zing and mellows [I], on a carrier gliding 1.4 kHz to 180 Hz. Through the 9-bit
    converter and dull output filter."""
    n = secs(0.3)
    f = d.glide(n, 1400.0, 180.0, 0.5)
    x = fm4(f, [(7, 3.0, d.decay(n, 0.06)), (3, 2.5, d.decay(n, 0.12)), (1, 2.0, d.decay(n, 0.25)), (1, 1.0, d.perc(n, 0.001, 0.28))], alg=0, fb=0.6)
    return d.finish(md_colour(x))


@preset("laser", "SNES chirp with echo", "16-bit", "feedback", level=-21.0, heard="kept",
        use="Player shoots, 16-bit Super Nintendo; soft, with echo")
def laser_16bit_snes(rng):
    """A looped soft-square 'sample' gliding smoothly from 2.6 kHz to 300 Hz in 180 ms with a real envelope, an 8 ms
    noise tick on the front, then the console's echo at 112 ms (EDL 7) with filtered feedback, all at 32 kHz [S for the
    echo and rate; I for the patch]."""
    n = secs(0.18)
    x = cycle(d.glide(n, 2600.0, 300.0, 0.6), SOFTSQ) * d.perc(n, 0.001, 0.2)
    x[:secs(0.008)] += d.noise(secs(0.008), rng) * 1.5 * d.decay(secs(0.008), 0.008)
    return d.finish(snes(d.pan(x, 0.15), edl=7, fb=0.35, mix=0.4))


def _pew(rng, seconds=0.16, f0=2200.0, f1=250.0):
    """The modern layered pew: body, low thud, high crack and a faint metal ring, each a few ms apart so the peaks do not stack."""
    n = secs(seconds)
    f = d.glide(n, f0, f1, 0.6)
    body = d.saturate((d.saw(f) * 0.6 + d.square(f * 1.005, width=0.3) * 0.4) * d.perc(n, 0.001, seconds * 1.1), 1.5)
    k = secs(0.09)
    thud = d.sine(d.glide(k, 160.0, 60.0)) * d.perc(k, 0.002, 0.09)
    c = secs(0.012)
    crack = d.hp(d.noise(c, rng), 6000.0) * d.perc(c, 0.0003, 0.012)
    ring = d.modal([f0 * 1.41, f0 * 2.15, f0 * 3.14], [0.15, 0.1, 0.07], [1.0, 0.6, 0.3], secs(0.16), rng, hardness=0.9)
    return d.layer([(crack, 0.0, -4.0), (body, 0.002, 0.0), (thud, 0.004, -3.0), (ring, 0.003, -16.0)])


@preset("laser", "Arcade rapid fire", "arcade", "feedback", level=-20.0, heard="kept",
        use="Rapid fire, six shots, modern arcade shooter")
def laser_arcade_burst(rng):
    """Six layered pews 75 ms apart, each with its own pitch (within a semitone either way), level (within 1.5 dB) and a
    small pan step, which is the variation the weapon-layering source describes [S]; one shared room."""
    parts = []
    for i in range(6):
        r = 2.0 ** (rng.uniform(-1.0, 1.0) / 12.0)
        shot = _pew(rng, 0.12, 2200.0 * r, 260.0 * r)
        parts.append((d.pan(d.mono(shot), rng.uniform(-0.25, 0.25)), i * 0.075, rng.uniform(-1.5, 1.5)))
    return d.finish(d.reverb(d.layer(parts), t60=0.6, mix=0.1, bright=0.6))


def _plasma_shot(rng, f0=1200.0):
    """A plasma shot: a slow unstable fall with an 80 Hz flutter, a sub under it and hiss riding the same flutter. Mono."""
    n = secs(0.45)
    t = np.arange(n) / SR
    f = d.glide(n, f0, 90.0, 0.8) * wobble(n, rng, 25.0, 0.04)
    am = 1.0 - 0.5 * (0.5 + 0.5 * np.sin(2 * np.pi * 80.0 * t))
    body = d.sweep(d.saw(f) + 0.5 * d.square(f * 0.5), "lp", d.glide(n, 5000.0, 300.0), q=1.5) * am * d.perc(n, 0.002, 0.5) * wobble(n, rng, 15.0, 0.15)
    sub = d.sine(d.glide(n, 70.0, 35.0, 0.6)) * d.perc(n, 0.003, 0.45)
    hiss = d.bp(d.noise(n, rng), 800.0, 5000.0) * am * d.perc(n, 0.001, 0.3)
    c = secs(0.015)
    crack = d.hp(d.noise(c, rng), 3000.0) * d.perc(c, 0.0003, 0.015)
    return d.saturate(d.mono(d.layer([(crack, 0.0, -3.0), (body, 0.0, 0.0), (sub, 0.002, 0.0), (hiss, 0.0, -8.0)])), 2.2)


@preset("laser", "Struck-wire pyew", "sci-fi", "feedback", level=-20.0, heard="kept",
        use="Sci-fi blaster shot with a whistling ring-out")
def laser_scifi_wire(rng):
    """The film blaster's origin is a hammer blow on a radio-tower guy wire [S]. This is the physics of that and nothing
    else: a stiff wire carries high frequencies faster, so the blow arrives as a falling chirp (here 10 kHz at 22 ms
    down to 400 Hz near 110 ms), and its first reflection, having gone three times as far, arrives as a longer, quieter
    whistle under it. Computed from the stiff-string dispersion law; the wire's length and stiffness are a guess [I]."""
    x = d.trim(unit(wire_strike(1.2, bounces=2, loss=0.7, top=14000.0)), -50.0)
    return d.finish(d.reverb(d.widen(x, rng, 0.2), t60=0.5, mix=0.08))


@preset("laser", "Film blaster", "cinematic", "feedback", level=-18.0, heard="kept",
        use="Space-movie blaster bolt in a trailer or scene")
def laser_cinematic_film_blaster(rng):
    """The struck-wire chirp (the struck-wire preset) with a shorter, tighter wire, on top of a low blast (noise under 400 Hz
    and a 90 to 45 Hz sine), then a 90 ms delay and a slow flanger on the tail, in a 1.2 s room. The blast and the
    delay-and-flange tail follow a fan account, not the designer [S, weak]."""
    w = d.trim(unit(wire_strike(1.2, t0=0.18, knee=350.0, bounces=2, loss=0.5)), -50.0)
    k = secs(0.2)
    blast = (d.lp(d.noise(k, rng), 400.0, 4) * 3.0 + d.sine(d.glide(k, 90.0, 45.0))) * d.perc(k, 0.001, 0.2)
    dry = d.mono(d.layer([(w, 0.0, 0.0), (d.saturate(unit(blast), 2.0), 0.0, -8.0)]))
    tail = flanger(d.delay(dry, 0.09, 0.35, 0.3), rate=0.3, lo=0.002, hi=0.004, mix=0.6)
    return d.finish(d.reverb(tail, t60=1.2, mix=0.15, bright=0.5, pre_delay=0.03))


@preset("laser", "Toy ray gun", "cartoon", "feedback", level=-21.0, heard="kept",
        use="Cartoon or 1950s toy ray gun fires")
def laser_cartoon_raygun(rng):
    """The other documented laser [S]: no noise, no filter, a pitch envelope plus an extreme pitch vibrato whose own
    speed is tied to the pitch. A triangle falls 1.9 kHz to 450 Hz in 0.5 s while it wobbles by a fifth, 38 times a
    second at the top slowing to 9."""
    n = secs(0.5)
    f = d.glide(n, 1900.0, 450.0, 0.8)
    rate = 38.0 * (f / 1900.0)
    lfo = np.sin(2 * np.pi * np.cumsum(rate) / SR)
    x = d.triangle(f * 2.0 ** (lfo * 3.5 / 12.0)) * d.perc(n, 0.003, 0.7)
    return d.finish(d.reverb(d.lp(x, 9000.0), t60=0.4, mix=0.08), fade_out=0.03)


# ================================================================ take damage
@preset("take_damage", "8-bit hurt blip", "8-bit", "feedback", level=-22.0, heard="kept",
        use="Player gets hurt, 8-bit; short falling blip")
def take_damage_8bit_hurt(rng):
    """NES pulse at 25 %, 660 Hz falling 4 semitones every frame for 8 frames with the volume stepping 15 down to 2 [I:
    in the usual range of 3 to 6 semitones a frame over 6 to 12 frames], and one frame of noise on the front."""
    p = pulse(step(nes_hz(660.0 * 2.0 ** (-4.0 * np.arange(8) / 12.0))), step([15, 14, 12, 10, 8, 6, 4, 2]), 0.25)
    nz = lfsr_noise(step(NCLK[[4]]), step([12]))
    return d.finish(chip_out(chip_mix((p, 1.0), (nz, 0.7))))


@preset("take_damage", "8-bit hit crunch", "8-bit", "feedback", level=-20.0, heard="kept",
        use="Player takes a heavy hit, 8-bit; noisy crunch")
def take_damage_8bit_thud(rng):
    """A frame table: noise rate index 5 to 12, one per frame, volume 15, 13, 11 ... 1 [I], with the
    triangle dropping 147 to 49 Hz under the first 6 frames as the thud."""
    nz = lfsr_noise(step(NCLK[[5, 6, 7, 8, 9, 10, 11, 12]]), step([15, 13, 11, 9, 7, 5, 3, 1]))
    t = tri(step(tri_hz([147, 123, 98, 73, 62, 49])), len(nz) + FRAME * 3)
    return d.finish(chip_out(chip_mix((nz, 1.0), (t, 1.0))))


@preset("take_damage", "SNES hurt", "16-bit", "feedback", level=-20.0, heard="kept",
        use="Player gets hurt, 16-bit Super Nintendo; slap and drop")
def take_damage_16bit_snes(rng):
    """A 'sampled' slap (30 ms of noise in the 800 Hz to 3 kHz band over a 150 to 70 Hz knock) and a soft-square
    'sample' falling smoothly from 800 to 160 Hz in 160 ms, fast at first (the falling blip of the 8-bit hurt,
    played as the SNES would: smooth pitch, real envelope), with the console echo at 64 ms. No source gives a 16-bit
    hurt patch [I]."""
    s, k, g = secs(0.03), secs(0.08), secs(0.16)
    slap = d.bp(d.noise(s, rng), 800.0, 3000.0) * d.perc(s, 0.0005, 0.03)
    knock = d.sine(d.glide(k, 150.0, 70.0)) * d.perc(k, 0.001, 0.08)
    drop = cycle(d.glide(g, 800.0, 160.0, 0.7), SOFTSQ) * d.perc(g, 0.002, 0.18)
    x = d.layer([(unit(slap), 0.0, -2.0), (unit(knock), 0.0, -6.0), (unit(drop), 0.01, 0.0)])
    return d.finish(snes(x, edl=4, fb=0.3, mix=0.3))


@preset("take_damage", "Hit marker", "arcade", "feedback", level=-23.0, heard="kept",
        use="Your shot lands on an enemy, modern shooter")
def take_damage_arcade_tick(rng):
    """A hit marker: a 3 ms click, a small struck-metal 'tink' (partials at 2, 3.46 and 5.8 kHz ringing 70, 45 and
    25 ms) and 20 ms of noise in the 3 to 7 kHz band [I]. Dry, about 80 ms."""
    c, p, b = secs(0.003), secs(0.08), secs(0.02)
    click = d.noise(c, rng) * d.decay(c, 0.003)
    tink = d.modal([2000.0, 3460.0, 5800.0], [0.07, 0.045, 0.025], [1.0, 0.5, 0.25], p, rng, hardness=0.9)
    nz = d.bp(d.noise(b, rng), 3000.0, 7000.0) * d.perc(b, 0.0005, 0.02)
    return d.finish(d.layer([(unit(click), 0.0, -6.0), (unit(tink), 0.0, 0.0), (unit(nz), 0.0, -8.0)]), fade_out=0.006)


# ================================================================ power-up
@preset("power_up", "8-bit rising run", "8-bit", "feedback", level=-22.0, heard="kept",
        use="Power-up collected, 8-bit; quick run of notes up")
def power_up_8bit_arp(rng):
    """NES pulse running up a major pentatonic from C4 to C6, 3 frames a note (heard as a run, not a chord [S]), with
    the very first frame an octave up for the 'plink' attack [S], duty 25 % turning to 50 % for the last note, which is
    held with a 4-bit decay."""
    notes = [60, 62, 64, 67, 69, 72, 74, 76, 79, 81]
    f = np.repeat(hz(notes), 3)
    f[0] *= 2.0
    v = np.tile([13, 11, 9], len(notes))
    f = np.concatenate([f, np.full(14, hz(84))])
    v = np.concatenate([v, vol_ramp(15, 1, 14)])
    du = np.concatenate([np.full(len(notes) * 3, 0.25), np.full(14, 0.5)])
    return d.finish(chip_out(pulse(step(nes_hz(f)), step(v), step(du))))


@preset("power_up", "8-bit sweep and twinkle", "8-bit", "feedback", level=-22.0, heard="kept",
        use="Power-up collected, 8-bit; whooping sweep, then twinkle")
def power_up_8bit_sweep(rng):
    """Pulse 1 on the chip's sweep unit going up (period shrinking by itself>>4 every 1/120 s: 220 Hz to about 2.9 kHz
    in a third of a second). Pulse 2 comes in at 12.5 % near the top and flickers between C7, E7, G7 and C8, a new note
    every frame, fading: the sparkle."""
    f1 = step(nes_sweep(507, 4, 40, down=False), tick=HALF)
    p1 = pulse(f1, step(vol_ramp(8, 15, 14).tolist() + [14, 12, 9, 6, 3, 1]), 0.5)
    order = [0, 2, 1, 3, 2, 0, 3, 1, 2, 3, 0, 2, 3, 1, 3, 2]
    p2 = pulse(step(nes_hz(hz(np.array([96, 100, 103, 108])[order]))), step(vol_ramp(11, 1, 16)), 0.125)
    return d.finish(chip_out(chip_mix((p1, 1.0), (d.pad_to(np.zeros(14 * FRAME), 14 * FRAME + len(p2)) + np.concatenate([np.zeros(14 * FRAME), p2]), 0.8))))


@preset("power_up", "8-bit item jingle", "8-bit", "jingle", level=-21.0, heard="kept",
        use="Got an item or treasure, 8-bit jingle")
def power_up_8bit_item(rng):
    """Three channels, an original four-note flourish in A major: pulse 1 plays A5, B5, C#6 (6 frames each, the last
    frame silent) then a held E6 with vibrato written as period steps; pulse 2 plays a sixth below and then alternates
    A5 and C#6 every frame in place of a chord [S]; the triangle plays the bass."""
    mel, low = [81, 83, 85], [73, 74, 76]
    f1 = np.concatenate([np.repeat(hz(mel), 6), hz(88) * (1.0 + 0.006 * np.tile([0, 1, 0, -1], 6) * (np.arange(24) > 7))])
    v1 = np.concatenate([np.tile([13, 13, 12, 11, 10, 0], 3), vol_ramp(15, 2, 24)])
    f2 = np.concatenate([np.repeat(hz(low), 6), hz(np.tile([81, 85], 12))])
    v2 = np.concatenate([np.tile([9, 9, 8, 7, 6, 0], 3), vol_ramp(10, 1, 24)])
    bass = np.concatenate([np.repeat(tri_hz(hz([57, 52, 57])), 6) * np.tile([1, 1, 1, 1, 1, 0], 3), np.full(16, tri_hz(hz(45))), np.zeros(8)])
    p1, p2 = pulse(step(nes_hz(f1)), step(v1), 0.25), pulse(step(nes_hz(f2)), step(v2), 0.5)
    return d.finish(chip_out(chip_mix((p1, 1.0), (p2, 0.7), (tri(step(bass)), 0.9))))


def _fm_bell(f, seconds, bright=1.0):
    """Mega Drive bell: two modulator-carrier pairs (algorithm 4, which the chip notes list for bells [S])."""
    n = secs(seconds)
    return fm4(np.full(n, float(f)), [(7, 1.6 * bright, d.decay(n, 0.15)), (1, 1.0, d.perc(n, 0.001, seconds)),
                                      (1, 1.0 * bright, d.decay(n, 0.3)), (2, 0.5, d.perc(n, 0.001, seconds * 0.7))], alg=4)


@preset("power_up", "Mega Drive bell run", "16-bit", "feedback", level=-21.0, heard="kept",
        use="Power-up collected, 16-bit Mega Drive; glassy bells")
def power_up_16bit_fm_bells(rng):
    """FM bells (two modulator-carrier pairs, the chip's algorithm 4 [S]) running up C major from C5 to C7, 60 ms apart
    and left to ring over each other on separate channels, the last one longer; through the 9-bit converter."""
    notes = [72, 76, 79, 84, 88, 91, 96]
    parts = [(_fm_bell(hz(m), 0.9 if i == len(notes) - 1 else 0.45), i * 0.06, -2.0 if i < len(notes) - 1 else 0.0) for i, m in enumerate(notes)]
    return d.finish(md_colour(d.mono(d.layer(parts))))


@preset("power_up", "SNES harp sweep", "16-bit", "feedback", level=-21.0, heard="kept",
        use="Power-up collected, 16-bit Super Nintendo; dreamy harp, echo")
def power_up_16bit_snes_harp(rng):
    """A fast harp-like glissando (plucked-string tones, 14 notes of a major scale 35 ms apart, panned left to right), a
    few high bell pings scattered after it, and the console echo at its longest, 240 ms (EDL 15) [S], all at 32 kHz with
    the soft top."""
    scale = [60, 62, 64, 65, 67, 69, 71, 72, 74, 76, 77, 79, 81, 84]
    parts = [(d.pan(d.pluck(hz(m), secs(0.5), rng, t60=0.6, bright=0.5), -0.6 + 1.2 * i / 13.0), i * 0.035, 0.0) for i, m in enumerate(scale)]
    for j in range(6):
        fq = hz(rng.choice([96, 100, 103, 108]))
        ping = d.modal([fq, fq * 2.76], [0.3, 0.15], [1.0, 0.3], secs(0.3), rng, hardness=0.9)
        parts.append((d.pan(ping, rng.uniform(-0.7, 0.7)), 0.45 + j * 0.07 + rng.uniform(0, 0.03), -10.0))
    return d.finish(snes(d.layer(parts), edl=15, fb=0.4, mix=0.35))


@preset("power_up", "SNES item fanfare", "16-bit", "jingle", level=-20.0, heard="kept",
        use="Got an item or treasure, 16-bit; small brass fanfare")
def power_up_16bit_snes_item(rng):
    """A sampled-brass-like tone (fixed harmonic recipe, 15 ms attack) playing G4, C5, E5 at 90 ms each and then a held
    G5 over a C major chord on a string-like tone, with the console echo at 128 ms. Original notes; no source documents
    a 16-bit item jingle."""
    parts = []
    for i, m in enumerate([67, 72, 76]):
        n = secs(0.1)
        parts.append((cycle(np.full(n, hz(m)), BRASS) * d.perc(n, 0.015, 0.25), i * 0.09, -2.0))
    n = secs(0.6)
    env = d.perc(n, 0.015, 0.9) * d.fade(np.ones(n), 0, 0.2)
    vib = 1.0 + 0.004 * np.sin(2 * np.pi * 5.5 * np.arange(n) / SR)
    parts.append((cycle(hz(79) * vib, BRASS) * env, 0.27, 0.0))
    for m, p in ((60, -0.5), (64, 0.0), (67, 0.5)):
        parts.append((d.pan(cycle(np.full(n, hz(m)), STRINGS) * env, p), 0.27, -9.0))
    return d.finish(snes(d.layer(parts), edl=8, fb=0.35, mix=0.35))


@preset("power_up", "Arcade riser and ding", "arcade", "feedback", level=-20.0, heard="kept",
        use="Power-up collected, modern arcade; rising warble, then ding")
def power_up_arcade_sweep(rng):
    """The modern riser recipe [S]: two saws rising two octaves (220 to 880 Hz) in 0.5 s with the filter cutoff on the
    same curve, a tremolo that speeds up from 6 to 22 Hz toward the top [S], a bell on arrival (partials 1, 2.76, 5.4,
    8.9) and a scatter of tiny high pings after it, in a small room."""
    n = secs(0.5)
    f = d.glide(n, 220.0, 880.0, 1.3)
    x = d.sweep(d.saw(f) + d.saw(f * 1.01), "lp", d.glide(n, 500.0, 9000.0, 1.3), q=1.5)
    trem = 1.0 - 0.45 * (0.5 + 0.5 * np.sin(2 * np.pi * np.cumsum(d.glide(n, 6.0, 22.0)) / SR))
    x = d.fade(x * trem * d.line(n, 0.3, 1.0), 0.005, 0.03)
    b = secs(0.9)
    bell = d.modal([1760.0, 1760 * 2.76, 1760 * 5.4, 1760 * 8.9], [0.8, 0.5, 0.3, 0.2], [1.0, 0.5, 0.25, 0.1], b, rng, hardness=0.8)
    parts = [(x, 0.0, -3.0), (bell, 0.48, 0.0)]
    for _ in range(12):
        fq = rng.uniform(3000.0, 8000.0)
        parts.append((d.pan(d.modal([fq, fq * 2.76], [0.2, 0.1], [1.0, 0.3], secs(0.2), rng, hardness=0.95), rng.uniform(-0.8, 0.8)), rng.uniform(0.45, 1.0), rng.uniform(-18.0, -10.0)))
    return d.finish(d.reverb(d.layer(parts), t60=0.6, mix=0.14, bright=0.8))


@preset("power_up", "Arcade item chime", "arcade", "jingle", level=-20.0, heard="kept",
        use="Item picked up, modern game; three quick bells")
def power_up_arcade_item(rng):
    """Three quick bell notes (A5, E6, A6, 70 ms apart, bell partials 1, 2.76, 5.4, 8.9) over a soft sine bloom on A3
    and a breath of high noise that swells and goes, in a small bright room [I]."""
    parts = []
    for i, m in enumerate([81, 88, 93]):
        f = hz(m)
        parts.append((d.pan(d.modal([f, f * 2.76, f * 5.4, f * 8.9], [0.7, 0.4, 0.25, 0.15], [1.0, 0.4, 0.2, 0.08], secs(0.8), rng, hardness=0.75), -0.3 + 0.3 * i), i * 0.07, 0.0))
    n = secs(0.5)
    parts.append((d.fade(d.sine(220.0, n) * d.bell_curve(n, 0.25, 0.2, 2.0), 0.01, 0.15), 0.0, -12.0))
    parts.append((d.widen(d.fade(d.hp(d.noise(n, rng), 7000.0) * d.bell_curve(n, 0.4, 0.2, 1.5), 0.01, 0.15), rng, 0.6), 0.05, -20.0))
    return d.finish(d.reverb(d.layer(parts), t60=0.7, mix=0.16, bright=0.8))


@preset("power_up", "Harp blessing", "fantasy", "feedback", level=-20.0, heard="kept",
        use="Magic buff or blessing, fantasy; harp and bells")
def power_up_fantasy_harp(rng):
    """A plucked-string glissando up two octaves of a Lydian scale, speeding up, moving left to right, landing on a soft
    bell chord (root, fifth, octave) in a 1.8 s hall [I: a harp glissando is the usual fantasy cue; the
    numbers are guesses]."""
    scale = [62, 64, 66, 68, 69, 71, 73, 74, 76, 78, 80, 81, 83, 85, 86]
    at = np.cumsum(np.linspace(0.07, 0.03, len(scale))) - 0.07
    parts = [(d.pan(d.pluck(hz(m), secs(1.2), rng, t60=1.4, bright=0.6), -0.7 + 1.4 * i / (len(scale) - 1)), float(at[i]), -3.0) for i, m in enumerate(scale)]
    for m, g in ((86, 0.0), (93, -4.0), (98, -7.0)):
        f = hz(m)
        parts.append((d.modal([f, f * 2.76, f * 5.4], [1.6, 0.9, 0.5], [1.0, 0.3, 0.1], secs(1.6), rng, hardness=0.5), float(at[-1]) + 0.05, g - 2.0))
    return d.finish(d.reverb(d.layer(parts), t60=1.8, mix=0.25, bright=0.7), fade_out=0.2)


# ================================================================ charge and release
def _chip_release(top_hz, frames=10):
    """The 8-bit shot: noise stepping down its rates under a pulse falling 5 semitones a frame from an octave above the charge's last pitch."""
    k = frames
    nz = lfsr_noise(step(NCLK[np.clip(4 + np.arange(k + 4) * 10 // (k + 3), 0, 15)]), step(vol_ramp(15, 1, k + 4)))
    p = pulse(step(nes_hz(top_hz * 2.0 * 2.0 ** (-5.0 * np.arange(k) / 12.0))), step(vol_ramp(15, 2, k)), 0.5)
    return chip_mix((nz, 0.9), (p, 1.0))


@preset("charge_release", "8-bit quick charge shot", "8-bit", "feedback", level=-21.0, heard="kept",
        use="Charged shot, 8-bit; short charge, then fire")
def charge_release_8bit_short(rng):
    """A chip recipe [I]: a pulse climbing one semitone every 2 frames for 24 frames (C4 up to B4) with the
    duty alternating 12.5 and 50 % every frame and the volume rising, a quiet short-mode noise tick every 4 frames as
    crackle; then the shot at 0.4 s: noise falling through its rates and a pulse falling from C6."""
    k = 24
    f = hz(60 + np.arange(k) // 2)
    ch = pulse(step(nes_hz(f)), step(vol_ramp(6, 15, k)), step(np.tile([0.125, 0.5], k // 2)))
    cr = lfsr_noise(step(np.full(k, NCLK[6])), step(np.tile([4, 0, 0, 0], k // 4)), "short")
    x = np.concatenate([chip_mix((ch, 1.0), (cr, 0.6)), _chip_release(float(nes_hz(hz(72))))])
    return d.finish(chip_out(x)), {"hit": k / 60.0}


@preset("charge_release", "8-bit long charge shot", "8-bit", "feedback", level=-21.0, heard="kept",
        use="Charged shot, 8-bit; long climb, shimmer, then fire")
def charge_release_8bit_long(rng):
    """1.5 s. For 72 frames two channels climb two octaves in semitone steps that come faster and faster (the
    accelerating curve is a guess [I]), triangle an octave under the pulse; then 18 frames 'fully charged':
    the pulse flips between the top note and a fifth above every frame while its duty cycles 50, 25, 12.5, 25 % [S, the
    duty cycle]; then the shot."""
    k, h = 72, 18
    semis = np.floor(24.0 * (np.arange(k) / k) ** 2)
    f = np.concatenate([hz(52 + semis), hz(76 + np.tile([0, 7], h // 2))])
    v = np.concatenate([vol_ramp(5, 13, k), np.full(h, 15)])
    du = np.concatenate([np.full(k, 0.25), np.tile([0.5, 0.25, 0.125, 0.25], h)[:h]])
    p = pulse(step(nes_hz(f)), step(v), step(du))
    t = tri(step(np.concatenate([tri_hz(hz(40 + semis)), np.full(h, tri_hz(hz(64)))])))
    cr = lfsr_noise(step(np.full(k + h, NCLK[5])), step(((np.arange(k + h) % np.maximum(2, 8 - np.arange(k + h) // 12)) == 0) * 5.0), "short")
    x = np.concatenate([chip_mix((p, 1.0), (t, 0.7), (cr, 0.6)), _chip_release(float(nes_hz(hz(76))), 12)])
    return d.finish(chip_out(x)), {"hit": (k + h) / 60.0}


@preset("charge_release", "Mega Drive charge blast", "16-bit", "feedback", level=-20.0, heard="kept",
        use="Charged shot, 16-bit Mega Drive; harsh blast")
def charge_release_16bit_fm(rng):
    """An FM tone rising 2.5 octaves in 0.9 s on an accelerating curve while its modulation deepens (it gets brighter
    and harsher), with the chip's tremolo stepping through three of its eight fixed rates, 6.37, 9.63 and 48.1 Hz, at
    its 5.9 dB depth [S]; then a feedback-noise FM blast falling 900 to 60 Hz with the second chip's noise on the front."""
    T = 0.9
    n = secs(T)
    u = np.linspace(0.0, 1.0, n)
    f = 110.0 * 2.0 ** (2.5 * u * u)
    rate = np.select([u < 0.4, u < 0.75], [6.37, 9.63], 48.1)
    am = 1.0 - 0.49 * (0.5 + 0.5 * np.sin(2 * np.pi * np.cumsum(rate) / SR))        # 5.9 dB down at the trough
    ch = fm4(f, [(3, 0.5 + 4.0 * u, 1.0), (1, 0.5 + 2.5 * u, 1.0), (2, 0.3 + 2.0 * u, 1.0), (1, 1.0, (0.25 + 0.75 * u) * am)], alg=0, fb=0.8)
    m = secs(0.45)
    blast = fm4(d.glide(m, 900.0, 60.0, 0.5), [(5, 4.0, d.decay(m, 0.3)), (3, 3.0, d.decay(m, 0.3)), (1, 2.5, d.decay(m, 0.4)), (1, 1.2, d.perc(m, 0.001, 0.45))], alg=0, fb=2.4)
    blast = blast + 0.6 * psg_noise(m, rng, [0, 1, 2, 4, 6, 9, 12, 15])
    return d.finish(md_colour(np.concatenate([d.fade(ch, 0.01, 0.004), blast]))), {"hit": T}


@preset("charge_release", "SNES charge shot", "16-bit", "feedback", level=-20.0, heard="kept",
        use="Charged shot, 16-bit Super Nintendo; echoing release")
def charge_release_16bit_snes(rng):
    """A looped string-like 'sample' rising two octaves in 1.2 s, accelerating, through a low-pass opening 300 Hz to
    8 kHz on the same curve [S, pitch and filter on one envelope] with a tremolo that speeds up from 3 to 40 Hz; the
    release is a noise burst, a 70 to 40 Hz knock and a falling tone, and the console echo (160 ms) is fed mostly by the
    release."""
    T = 1.2
    n = secs(T)
    u = np.linspace(0.0, 1.0, n)
    f = 130.0 * 2.0 ** (2.0 * u * u)
    trem = 1.0 - 0.5 * (0.5 + 0.5 * np.sin(2 * np.pi * np.cumsum(3.0 * (40.0 / 3.0) ** u) / SR))
    ch = d.sweep(cycle(f, STRINGS) + cycle(f * 1.006, STRINGS), "lp", 300.0 * (8000.0 / 300.0) ** (u * u), q=1.2) * trem * (0.2 + 0.8 * u)
    m, b = secs(0.3), secs(0.12)
    rel = d.layer([(d.lp(d.noise(b, rng), 6000.0) * d.perc(b, 0.0005, 0.12) * 2.0, 0.0, 0.0),
                   (d.sine(d.glide(m, 70.0, 40.0)) * d.perc(m, 0.001, 0.3), 0.0, 0.0),
                   (cycle(d.glide(m, 2080.0, 150.0, 0.5), SOFTSQ) * d.perc(m, 0.001, 0.3), 0.0, -3.0)])
    dry = d.layer([(d.fade(ch, 0.01, 0.004), 0.0, -4.0)])
    wet = snes_echo(d.layer([(dry * 0.25, 0.0, 0.0), (rel, T, 0.0)]), edl=10, fb=0.45, mix=0.45)
    return d.finish(snes_colour(d.layer([(dry * 0.75, 0.0, 0.0), (wet, 0.0, 0.0)]))), {"hit": T}


def _charge(rng, T, f0=100.0, octs=2.5):
    """The accelerating charge: saw pitch, filter and loudness on one late-rising curve, tremolo 3 Hz rising to 40 Hz."""
    n = secs(T)
    u = np.linspace(0.0, 1.0, n)
    f = f0 * 2.0 ** (octs * u * u)
    x = d.sweep(d.saw(f) * 0.6 + d.saw(f * 1.007) * 0.4 + d.square(f * 0.5) * 0.3, "lp", 300.0 * (8000.0 / 300.0) ** (u * u), q=1.3)
    am = 1.0 - 0.5 * (0.5 + 0.5 * np.sin(2 * np.pi * np.cumsum(3.0 * (40.0 / 3.0) ** u) / SR))
    return d.fade(x * am * (0.2 + 0.8 * u), 0.01, 0.004), f0 * 2.0 ** octs


def _release(rng, top):
    """The release: noise click, 60 to 35 Hz thump, a bright chirp falling from four times the charge's last pitch."""
    c, k, m = secs(0.015), secs(0.25), secs(0.2)
    click = d.noise(c, rng) * d.decay(c, 0.015) * 2.0
    thump = d.saturate(d.sine(d.glide(k, 60.0, 35.0)) * d.perc(k, 0.001, 0.25), 2.0)
    f = d.glide(m, top * 4.0, 150.0, 0.6)
    chirp = d.saturate((d.saw(f) * 0.6 + d.square(f * 1.004, width=0.3) * 0.4) * d.perc(m, 0.001, 0.22), 1.5)
    return d.mono(d.layer([(click, 0.0, 0.0), (thump, 0.002, 0.0), (chirp, 0.003, -2.0)]))


@preset("charge_release", "Arcade quick charge shot", "arcade", "feedback", level=-19.0, heard="kept",
        use="Charged shot, modern arcade; half-second charge")
def charge_release_arcade_short(rng):
    """The charge at 0.5 s: a saw rising 2.5 octaves from 100 Hz on an accelerating curve [S for a slow-attack
    pitch envelope of about two octaves; the curve is a guess [I]], the filter opening on the same curve, tremolo
    speeding 3 to 40 Hz, a 40 ms gap, then a click, a 60 to 35 Hz thump and a chirp that starts four times above where
    the charge stopped. Small room."""
    T, gap = 0.5, 0.04
    ch, top = _charge(rng, T)
    x = d.layer([(unit(ch), 0.0, -7.0), (unit(_release(rng, top)), T + gap, 0.0)])
    return d.finish(d.reverb(x, t60=0.7, mix=0.12, bright=0.5)), {"hit": T + gap}


@preset("charge_release", "Arcade long charge shot", "arcade", "feedback", level=-18.0, heard="kept",
        use="Charged shot, modern arcade; long build, big hit")
def charge_release_arcade_long(rng):
    """1.8 s, built as the forum advice says [S, weak]: a pitched build-up, a noise whoosh rising under
    it, the pulsing on the whole build-up, a flanger over all of it; a whoosh into the hit [S], a 50 ms gap, then the
    release with its sub, in a 1.2 s room."""
    T, gap = 1.8, 0.05
    ch, top = _charge(rng, T, 80.0, 2.8)
    n = secs(T)
    u = np.linspace(0.0, 1.0, n)
    whoosh = d.sweep(d.noise(n, rng, "pink"), "bp", 300.0 * (6000.0 / 300.0) ** (u * u), q=2.5) * u ** 2 * (1.0 - 0.4 * (0.5 + 0.5 * np.sin(2 * np.pi * np.cumsum(3.0 * (40.0 / 3.0) ** u) / SR)))
    build = flanger(d.fade(ch + 2.5 * whoosh, 0.01, 0.006), rate=0.4, lo=0.001, hi=0.005, mix=0.6)
    rel = d.reverb(_release(rng, top), t60=1.2, mix=0.2, bright=0.5, pre_delay=0.03)
    x = d.layer([(d.reverb(build, t60=0.5, mix=0.08), 0.0, -6.0), (rel, T + gap, 0.0)])
    return d.finish(x), {"hit": T + gap}


@preset("charge_release", "Arcade charge hum loop", "arcade", "bed", level=-24.0, heard="kept",
        use="Held while charging, modern arcade; humming loop", loops=True)
def charge_release_arcade_hold(rng):
    """The charged state held, 8 s: saws at 220 and 221 Hz and a fifth at 330 Hz (beating once a second), low-passed at
    2.5 kHz, pulsing 12 times a second with a slow swell every 2 s, plus quiet crackle in the 2 to 6 kHz band. Every
    rate is a whole number of cycles in the loop and the noise is filtered round the join, so it is periodic by
    construction [I]."""
    L = 8.0
    n = secs(L)
    t = np.arange(2 * n) / SR
    x = d.saw(220.0, 2 * n) + d.saw(221.0, 2 * n) + 0.6 * d.saw(330.0, 2 * n) + 0.5 * d.sine(110.0, 2 * n)
    x = d.lp(x, 2500.0, 2) * (1.0 - 0.4 * (0.5 + 0.5 * np.sin(2 * np.pi * 12.0 * t))) * (0.85 + 0.15 * np.sin(2 * np.pi * 0.5 * t))
    cr = circ_band(rng.standard_normal(n) * (rng.random(n) < 0.0003) * 30.0, 2000.0, 6000.0)   # about 14 sparks a second
    side = circ_band(rng.standard_normal(n), 300.0, 3000.0) * 0.02
    x = x[n:] * 0.25 + cr * 0.12
    return as_loop(np.stack([x + side, x - side], axis=1))


@preset("charge_release", "Plasma charge shot", "sci-fi", "feedback", level=-18.0, heard="kept",
        use="Charged shot, sci-fi plasma gun; unstable and heavy")
def charge_release_scifi_plasma(rng):
    """Plasma-gun design notes [S]: the charge's pitch rises into the shot and falls after it, and pitch and level wander
    at random so it sounds unstable and violent. A 1 s accelerating rise from 90 Hz with random wander and crackle that
    thickens, then the plasma shot starting from the charge's last pitch, in a 1.4 s room [I for the numbers]."""
    T = 1.0
    n = secs(T)
    u = np.linspace(0.0, 1.0, n)
    f = 90.0 * 2.0 ** (2.6 * u * u) * wobble(n, rng, 18.0, 0.05)
    x = d.sweep(d.saw(f) + 0.6 * d.square(f * 0.5) + 0.4 * d.saw(f * 1.5), "lp", 250.0 * (7000.0 / 250.0) ** (u * u), q=2.0)
    x = x * (0.15 + 0.85 * u) * wobble(n, rng, 12.0, 0.25) * (1.0 - 0.5 * u * (0.5 + 0.5 * np.sin(2 * np.pi * 80.0 * np.arange(n) / SR)))
    cr = d.hp(rng.standard_normal(n) * (rng.random(n) < 0.0005 + 0.01 * u ** 3), 2500.0) * 4.0
    ch = d.saturate(d.fade(x + cr * u, 0.01, 0.003) * 0.7, 1.6)
    top = 90.0 * 2.0 ** 2.6
    x = d.layer([(d.widen(ch, rng, 0.3), 0.0, -5.0), (_plasma_shot(rng, top * 2.0), T, 0.0)])
    return d.finish(d.reverb(x, t60=1.4, mix=0.16, bright=0.4, pre_delay=0.04)), {"hit": T}


# ================================================================ health low (all loops)
@preset("health_low", "8-bit two-tone alarm", "8-bit", "signal", level=-23.0, heard="kept",
        use="Low health warning, 8-bit handheld; two-tone beep", loops=True)
def health_low_8bit_twotone(rng):
    """The Pokemon Red/Blue low-health alarm, from the values in the game's published disassembly (pret/pokered) [S]: one
    Game Boy pulse channel at 50 % duty, a high tone at period $750 (745 Hz [C]) for 10 frames and a low tone at $6EE
    (478 Hz [C]) for the other 21 of a 31-frame cycle (0.52 s) [C], each tone retriggered at volume 14 and stepping down
    every 2 envelope ticks (31 ms). 16 cycles."""
    fps = 59.7275
    cyc, hi = int(round(31 * SR / fps)), int(round(10 * SR / fps))

    def tone(f, n):
        return pulse(np.full(n, f), np.maximum(14 - np.arange(n) // (2 * GB64), 0), 0.5)

    one = np.concatenate([tone(131072.0 / (2048 - 0x750), hi), tone(131072.0 / (2048 - 0x6EE), cyc - hi)])
    return as_loop(cycles(one, 16, lambda x: chip_out(d.mono(x))))


@preset("health_low", "8-bit double beep", "8-bit", "signal", level=-24.0, heard="kept",
        use="Low health warning, 8-bit; double beep", loops=True)
def health_low_8bit_beep(rng):
    """An NES-style warning in the manner of the low-hearts beep (whose pitch no source states, so the note is a guess [I]): a
    50 % pulse near 880 Hz, two 5-frame beeps 3 frames apart, volume 12 stepping down, in a 36-frame (0.6 s) cycle. 14
    cycles."""
    v = np.zeros(36)
    v[0:5], v[8:13] = [12, 11, 10, 8, 6], [12, 11, 10, 8, 6]
    one = pulse(np.full(36 * FRAME, float(nes_hz(880.0))), step(v), 0.5)
    return as_loop(cycles(one, 14, lambda x: chip_out(d.mono(x))))


@preset("health_low", "Monitor alarm", "arcade", "signal", level=-23.0, heard="kept",
        use="Low health warning, modern game; serious triple beep", loops=True)
def health_low_arcade_alarm(rng):
    """Built to the medical-alarm rules [S]: a fundamental under 1 kHz (880 Hz) with four
    harmonics kept within 15 dB of it, pulses with 20 ms rise and fall, in bursts of three (the medium-priority shape),
    then a pause; one burst every 1.2 s [I for the spacing, which the source did not give]. Small room. 8 bursts."""
    k = secs(0.14)
    p = cycle(np.full(k, 880.0), [1.0, 0.6, 0.5, 0.35, 0.25]) * d.fade(np.ones(k), 0.02, 0.02)
    one = np.zeros(secs(1.2))
    for i in range(3):
        one[secs(i * 0.2):secs(i * 0.2) + k] += p
    return as_loop(cycles(one, 8, lambda x: d.reverb(x, t60=0.4, mix=0.1)[:len(x)]))


@preset("health_low", "Heartbeat", "horror", "bed", level=-22.0, heard="kept",
        use="Low health or dread, horror; heartbeat loop", loops=True)
def health_low_horror_heartbeat(rng):
    """The heartbeat option [S: one project used 95 beats a minute]: two thumps a beat, a 70 to 50 Hz sine with a short
    decay and a little 150 to 900 Hz knock so small speakers have something, the second at 60 % level 170 ms after the
    first, and a very quiet steady 3.2 kHz sine over it [I]. 16 beats."""
    beat = int(round(SR * 60.0 / 95.0))
    k = secs(0.2)
    th = d.sine(d.glide(k, 70.0, 50.0)) * d.perc(k, 0.004, 0.18) + 5.0 * d.bp(d.noise(k, rng), 150.0, 900.0) * d.perc(k, 0.002, 0.05)
    one = np.zeros(beat)
    one[:k] += th
    one[secs(0.17):secs(0.17) + k] += 0.6 * th
    x = cycles(one, 16, lambda y: d.reverb(d.saturate(y, 1.5), t60=0.5, mix=0.1, bright=0.2)[:len(y)])
    f = round(3200.0 * len(x) / SR) * SR / len(x)                     # whole cycles in the loop
    return as_loop(x + d.stereo(d.sine(f, len(x)) * 0.004 * np.max(np.abs(x))))


@preset("health_low", "Ship klaxon", "sci-fi", "signal", level=-23.0, heard="kept",
        use="Low health or hull damage, sci-fi cockpit klaxon", loops=True)
def health_low_scifi_klaxon(rng):
    """A rising 'whoop' once a second: two saws climbing 420 to 640 Hz in 0.35 s through a band-pass at 1.1 kHz with a
    quick fall at the end, in a 0.6 s room, then silence [I: no source; the rising whoop is the film-computer
    convention]. 10 cycles."""
    k = secs(0.4)
    f = np.concatenate([d.glide(secs(0.35), 420.0, 640.0, 0.8), d.glide(k - secs(0.35), 640.0, 500.0)])
    w = d.sweep(d.saw(f) + d.saw(f * 1.01), "bp", 1100.0, q=1.5) * d.fade(np.ones(k), 0.01, 0.04)
    one = d.pad_to(w, secs(1.0))
    return as_loop(cycles(one, 10, lambda x: d.reverb(d.saturate(x, 1.3), t60=0.6, mix=0.14)[:len(x)]))


# ================================================================ dialogue blip
LINE = "The gate is open. Take this with you."                        # 28 letters; spaces and the full stops are silent


def _line(char_s, blip, stop=5):
    """One blip per letter at a steady pace; a space is one silent step and a full stop a longer one [S: punctuation is silent]."""
    t, parts = 0.0, []
    for i, ch in enumerate(LINE):
        if ch.isalpha():
            parts.append((blip(i, ord(ch.upper()) - 65), t, 0.0))
            t += char_s
        else:
            t += char_s * (stop if ch == "." else 1)
    return d.layer(parts)


def _strip(blips, gap=0.3, level=False):
    return d.layer([(unit(b) if level else b, i * gap, 0.0) for i, b in enumerate(blips)])


def _chip_blips():
    return {
        "low": pulse(step(nes_hz([196.0] * 3)), step([12, 8, 4]), 0.5),
        "mid": pulse(step(nes_hz([440.0] * 2)), step([12, 6]), 0.25),
        "high": pulse(step(nes_hz([988.0] * 2)), step([10, 5]), 0.125),
        "soft": tri(step([float(tri_hz(440.0))] * 3 + [0.0])) * 0.9,
        "harsh": lfsr_noise(step(NCLK[[4, 4]]), step([14, 7]), "short"),
    }


@preset("text_blip", "8-bit five voices", "8-bit", "feedback", level=-23.0, heard="kept",
        use="Dialogue blips, 8-bit; five character voices to pick")
def text_blip_8bit_voices(rng):
    """Five single blips 0.3 s apart, in this order: low (50 % pulse, 196 Hz, 3 frames), mid (25 %, 440 Hz, 2 frames),
    high (12.5 %, 988 Hz, 2 frames), soft (the triangle at 440 Hz, 3 frames), harsh (short-mode noise buzzing near
    300 Hz, 2 frames) [I from the chip facts]."""
    b = _chip_blips()
    x = d.mono(_strip([b[k] for k in ("low", "mid", "high", "soft", "harsh")]))
    return d.finish(chip_out(x))


@preset("text_blip", "8-bit talking line", "8-bit", "feedback", level=-23.0, heard="kept",
        use="Character talks as text prints, 8-bit")
def text_blip_8bit_line(rng):
    """The mid voice (25 % pulse, 2 frames on, 1 off) at 3 frames a letter (20 letters a second, above the sourced 30 ms
    minimum gap [S]). Each letter's pitch is set from the letter itself (its place in the alphabet picks one of five
    steps within two semitones of A4) [S for pitch from the character; I for the mapping]. Spaces and full stops are
    silent [S]."""
    def blip(i, c):
        return pulse(step(nes_hz([440.0 * 2.0 ** (((c * 2) % 5 - 2) / 12.0)] * 2)), step([11, 5]), 0.25)
    return d.finish(chip_out(d.mono(_line(3 / 60.0, blip))))


@preset("text_blip", "8-bit typewriter ticks", "8-bit", "feedback", level=-24.0, heard="kept",
        use="Narration text printing, 8-bit; unpitched ticks")
def text_blip_8bit_typewriter(rng):
    """No pitch at all: the noise channel, one frame at volume 10 and one at 3, at rate index 4, 5 or 6 chosen by the
    letter [I: a typewriter tick], 3 frames a letter."""
    def blip(i, c):
        return lfsr_noise(step(np.full(2, NCLK[4 + c % 3])), step([10, 3]))
    return d.finish(chip_out(d.mono(_line(3 / 60.0, blip))))


@preset("text_blip", "16-bit five voices", "16-bit", "feedback", level=-23.0, heard="kept",
        use="Dialogue blips, 16-bit; five character voices to pick")
def text_blip_16bit_voices(rng):
    """Five single blips 0.3 s apart: low (soft-square sample, 160 Hz with a small downward bend), mid (flute-like,
    520 Hz), high (FM bell, 1245 Hz), soft (hollow mallet tone, 400 Hz, 8 ms attack), all at the SNES's 32 kHz with no
    echo, and harsh (a Mega Drive FM buzz at 220 Hz through the gritty converter) [I]."""
    n = secs(0.06)
    low = cycle(d.glide(n, 170.0, 150.0), SOFTSQ) * d.perc(n, 0.002, 0.07)
    mid = tone_burst(520.0, 0.05, 0.003, 0.05, FLUTE)
    high = _fm_bell(1245.0, 0.08)
    soft = tone_burst(400.0, 0.07, 0.008, 0.07, HOLLOW)
    m = secs(0.07)
    harsh = md_colour(fm4(np.full(m, 220.0), [(3, 3.0, 1.0), (2, 2.5, 1.0), (1, 2.0, 1.0), (1, 1.0, d.perc(m, 0.002, 0.08))], alg=0, fb=1.5))
    clean = snes_colour(_strip([low, mid, high, soft], level=True))
    return d.finish(d.layer([(clean, 0.0, 0.0), (unit(harsh) * 0.7, 1.2, 0.0)]))


@preset("text_blip", "SNES talking line", "16-bit", "feedback", level=-23.0, heard="kept",
        use="Character talks as text prints, 16-bit; gentle")
def text_blip_16bit_line(rng):
    """The flute-like sample at 60 ms a letter; each letter's pitch is random within one semitone either way of 520 Hz,
    which is narrower than the 0.8 to 1.2 rate range one source calls organic [S], and vowels are a little longer than
    consonants [I]. A trace of the console echo at 32 ms; a longer one would smear the letters."""
    def blip(i, c):
        vowel = c in (0, 4, 8, 14, 20)
        return tone_burst(520.0 * 2.0 ** (rng.uniform(-1.0, 1.0) / 12.0), 0.055 if vowel else 0.04, 0.003, 0.055 if vowel else 0.035, FLUTE)
    return d.finish(snes(_line(0.06, blip), edl=2, fb=0.2, mix=0.15))


@preset("text_blip", "Soft five voices", "ui", "feedback", level=-25.0, heard="kept",
        use="Dialogue blips, modern game or app; five soft voices")
def text_blip_ui_voices(rng):
    """Five single blips 0.3 s apart in a modern soft style, each with a 2 to 6 ms attack so none clicks [I]: low
    (220 Hz sine with a little second harmonic), mid (500 Hz), high (1100 Hz), soft (400 Hz under a breath of low-passed
    noise), harsh (a saw at 150 Hz through a band-pass at 900 Hz)."""
    low = tone_burst(220.0, 0.05, 0.003, 0.05, (1.0, 0.25))
    mid = tone_burst(500.0, 0.04, 0.003, 0.04, (1.0, 0.15))
    high = tone_burst(1100.0, 0.035, 0.002, 0.03, (1.0, 0.1))
    n = secs(0.06)
    soft = tone_burst(400.0, 0.06, 0.006, 0.06) + d.lp(d.noise(n, rng), 1500.0) * d.perc(n, 0.006, 0.04) * 0.5
    harsh = d.sweep(d.saw(150.0, n), "bp", 900.0, q=3.0) * d.perc(n, 0.003, 0.06)
    return d.finish(_strip([low, mid, high, soft, harsh], level=True))


@preset("text_blip", "Soft talking line", "ui", "feedback", level=-25.0, heard="kept",
        use="Character talks as text prints, modern; soft")
def text_blip_ui_line(rng):
    """The per-speaker recipe [S+I]: a soft sine blip, 2 ms attack, base 420 Hz, each letter's pitch multiplied by a
    random 0.8 to 1.2 (the sourced 'organic' range [S]); vowels 55 ms, consonants 28 ms [I]; 45 ms a letter (22 a
    second), spaces and full stops silent [S]. A hint of room."""
    def blip(i, c):
        vowel = c in (0, 4, 8, 14, 20)
        return tone_burst(420.0 * rng.uniform(0.8, 1.2), 0.055 if vowel else 0.028, 0.002, 0.05 if vowel else 0.028, (1.0, 0.2, 0.05))
    return d.finish(d.reverb(_line(0.045, blip), t60=0.25, mix=0.05))


_VOWELS = {0: (700.0, 1200.0), 4: (500.0, 1900.0), 8: (300.0, 2300.0), 14: (450.0, 900.0), 20: (350.0, 800.0)}


@preset("text_blip", "Creature babble", "cartoon", "feedback", level=-22.0, heard="kept",
        use="Small creature or cute character talking, cartoon")
def text_blip_cartoon_babble(rng):
    """The formant recipe [I, after the letter-to-sound approach of the documented babble voices [S]]: each letter is
    55 ms of a saw near 260 Hz (times a random 0.8 to 1.2 [S]) through two band-passes. Vowels take the two resonances
    of that vowel (a: 700 and 1200 Hz ... i: 300 and 2300 Hz, textbook values remembered [K]); consonants get a neutral 500 and 1500 Hz and a 12 ms
    noise onset. 60 ms a letter. Not a voice and not speech."""
    def blip(i, c):
        n = secs(0.055)
        f0 = 260.0 * rng.uniform(0.8, 1.2)
        src = d.saw(d.glide(n, f0 * 1.06, f0 * 0.94))
        f1, f2 = _VOWELS.get(c, (500.0, 1500.0))
        y = (d.sweep(src, "bp", f1, q=5.0) + 0.6 * d.sweep(src, "bp", f2, q=6.0)) * d.perc(n, 0.004, 0.07) * d.fade(np.ones(n), 0, 0.012)
        if c not in _VOWELS:
            k = secs(0.012)
            y[:k] += d.hp(d.noise(k, rng), 2000.0) * d.perc(k, 0.001, 0.012) * 0.4
        return y
    return d.finish(d.reverb(_line(0.06, blip), t60=0.25, mix=0.06))
