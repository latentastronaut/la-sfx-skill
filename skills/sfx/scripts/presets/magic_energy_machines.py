"""Magic, energy and machines: 8-bit spells and a shield, starship engines and interiors, servos and robots, machine
hums.

The machine sounds follow Andy Farnell's published patches (motor, fan, mains hum, jet engine) and the physics of
transformers, fan blades and gear teeth. No designer has published numbers for spells, bridge beeps or servo pitches,
so those presets say where they are guesses. In the notes on how each is made, [S#] marks a value a published source
states (the key is below), [M] one measured from a reference recording (used as a reference only, no samples taken),
and [I] a guess.

  S1  Andy Farnell, Designing Sound, practical 21 (motors)       S2  a SuperCollider port of that motor patch
  S3  Farnell, practical 16 (electricity: mains hum)              S4  Farnell, practical 24 (jet engine)
  S5  Farnell, practical 23 (fans)                                S6  Farnell, practical 11 (fire)
  S12 Ben Burtt interviewed on the robot of WALL-E                S14 fan blade-pass frequency (Engineering ToolBox)
  S15 why transformers hum at 100 or 120 Hz (magnetostriction)    S16 mains hum (Wikipedia)
  S19 a hand-built starship bridge bed on Freesound and its notes S21 how the R2-D2 voice was synthesized (MusicRadar)
  S24 sound-design articles on robots, servos and starship ambiences (excerpts)
  S25 the sfxr parameters (pyfxr's documentation)                 S26 jsfxr

Loops here are not crossfaded. Every layer of a loop is built to repeat exactly in the loop's length (tones on whole
numbers of cycles, noise and filters worked in the frequency domain, events and room tails wrapped round the end), so
the last sample runs into the first.
"""
import numpy as np
from scipy import signal

import sfx_dsp as d
from sfx_ambience import bpq, tint, unit
from sfx_dsp import SR, secs
from sfx_presets import preset, sound

TAU = 2.0 * np.pi

sound("magic_spell", "Magic spell")
sound("shield", "Shield, force field")
sound("ship_engine", "Ship engine")
sound("ship_interior", "Ship interior")
sound("servo", "Servo, robot")
sound("machine_hum", "Machine hum")


# ---------------------------------------------------------------- helpers: things that repeat exactly (for loops)
def fit(f, T):
    """The nearest frequency that completes a whole number of cycles in T seconds, so a steady tone loops with no join."""
    return max(1, round(f * T)) / T


def clp(f, fc, order=2):
    """Low-pass gain curve (for cfilt and cnoise)."""
    return 1.0 / np.sqrt(1.0 + (f / fc) ** (2 * order))


def chp(f, fc, order=2):
    """High-pass gain curve."""
    return 1.0 / np.sqrt(1.0 + (fc / np.maximum(f, 1e-6)) ** (2 * order))


def cres(f, f0, q):
    """Resonant band-pass gain curve, 1 at f0."""
    return 1.0 / np.sqrt(1.0 + q * q * (f / f0 - f0 / np.maximum(f, 1e-6)) ** 2)


def cfilt(x, gain):
    """Filter a sound as if it went round in a circle: what leaves the end comes back in at the start. gain(f) -> curve."""
    def one(ch):
        return np.fft.irfft(np.fft.rfft(ch) * gain(np.fft.rfftfreq(len(ch), 1.0 / SR)), len(ch))
    return d.per_channel(one, x)


def cnoise(n, rng, lo=None, hi=None, tilt=0.0, order=2):
    """Noise that repeats exactly every n samples, band-limited lo..hi, tilted in dB per octave. Loudness 1 (rms)."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1.0 / SR)
    g = (np.maximum(f, 20.0) / 1000.0) ** (tilt / 6.0206)
    if lo:
        g = g * chp(f, lo, order)
    if hi:
        g = g * clp(f, hi, order)
    g[0] = 0.0
    return unit(np.fft.irfft(spec * g, n))


def cslow(n, rng, hz, lo=0.0, hi=1.0):
    """A slow random curve between lo and hi that repeats every n samples: low-passed noise, which is how Farnell moves
    levels instead of a fixed-rate wobble [S3][S6]."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1.0 / SR)
    g = 1.0 / (1.0 + (f / hz) ** 4)
    g[0] = 0.0
    y = np.fft.irfft(spec * g, n)
    return lo + (hi - lo) * (0.5 + 0.5 * y / (np.max(np.abs(y)) + 1e-12))


def fold(x, n):
    """Wrap everything after n samples back onto the start, so a tail that runs past the loop point carries on round it."""
    out, rest = x[:n].copy(), x[n:]
    while len(rest):
        k = min(len(rest), n)
        out[:k] += rest[:k]
        rest = rest[k:]
    return out


def cput(out, x, at, pos=0.0, gain=1.0):
    """Add a mono event to a stereo loop at sample `at`; what runs off the end comes back in at the start."""
    idx = (int(at) + np.arange(min(len(x), len(out)))) % len(out)
    th = (pos + 1.0) * np.pi / 4.0
    out[idx, 0] += x[:len(idx)] * (gain * np.cos(th))
    out[idx, 1] += x[:len(idx)] * (gain * np.sin(th))


def croom(x, t60=0.8, mix=0.2, bright=0.5, seed=0):
    """A room on a loop: the reverb tail is wrapped round the loop point."""
    xs = d.stereo(x)
    wet = fold(d.convolve(xs, d.reverb_ir(t60, bright, 0.012, seed)), len(xs))
    return xs * (1.0 - mix) + wet * mix


def cwiden(x, rng, amount=0.5):
    """sfx_dsp.widen for loops: the same short side echo, wrapped round the loop point."""
    k = secs(0.025)
    burst = rng.standard_normal(k) * np.exp(-np.arange(k) / (k / 4.0))
    burst[:secs(0.002)] = 0.0
    burst = burst / np.sqrt(np.sum(burst * burst))
    side = cfilt(fold(signal.fftconvolve(x, burst), len(x)), lambda f: chp(f, 200.0)) * amount
    return np.stack([x + side, x - side], axis=1)


def loop_out(x):
    """The last step of a loop: nothing here may fade or filter, or the join would show. The loop is turned so that the
    file begins where the wave is nearest zero: started from silence it then does not open with a step."""
    xs = d.stereo(x)
    xs = xs - xs.mean(axis=0)
    size = np.abs(xs).max(axis=1)
    return d.finish(np.roll(xs, -int(np.argmin(size + np.roll(size, 1))), axis=0), fade_in=0, fade_out=0, dc=False, tail_db=None)


def mix_loop(layers, mix):
    """Mix named layers at the levels in `mix` (dB) and finish them as a loop. Keeping the layers apart until here lets a
    bed's air be measured against the sounds that make the place."""
    return loop_out(sum(layers[k] * d.db(g) for k, g in mix.items()))


def pk(x):
    """Set the peak to 1, so layers can be mixed in dB against each other."""
    return x / (np.max(np.abs(x)) + 1e-12)


def mtof(m):
    """MIDI note number to Hz (69 = A 440)."""
    return 440.0 * 2.0 ** ((m - 69) / 12.0)


# ---------------------------------------------------------------- helpers: early console chips
# A simpler chip voice than sfx_chip (naive pulses, noise drawn from the rng): these presets were made with it, and
# sfx_chip's band-limited pulses and shift-register noise would change their samples.
FRAME = secs(1.0 / 60.0)                                       # a console's sound driver changes pitch and volume once per video frame


def frames(values):
    """Hold each value for one 60 Hz video frame."""
    return np.repeat(np.asarray(values, dtype=float), FRAME)


def vol4(env):
    """A chip's 4-bit volume: 16 steps."""
    return np.round(np.clip(env, 0.0, 1.0) * 15.0) / 15.0


def tri4(freq):
    """The triangle channel of an 8-bit console: a triangle wave drawn in 16 steps, at one fixed volume."""
    return np.round(d.triangle(freq) * 7.5) / 7.5


def chip_noise(n, rng, rate):
    """The noise channel: a random high or low level, changed `rate` times a second (a low rate rumbles, a high one hisses)."""
    idx = (np.cumsum(np.broadcast_to(np.asarray(rate, dtype=float), (n,))) / SR).astype(int)
    return rng.choice([-1.0, 1.0], idx[-1] + 2)[idx]


def chip_out(x):
    """8-bit sounds leave the chip as they are: mono, no room, no fade beyond a few samples."""
    return d.finish(x * 0.5, fade_in=0.0003, fade_out=0.002, tail_db=None)


# ---------------------------------------------------------------- helpers: motors and gears
def move_speed(n, rise=0.4, fall=0.3, stop=0.35, halt=0.015):
    """A move's speed over time, 0 to 1. Farnell's motor runs up on a fast-rise curve and runs down in a straight line
    [S1]; a servo also slows as it nears its target but then stops dead, it does not fade out [S24]. rise and fall are
    shares of the move; stop is the speed it is still doing when it halts."""
    a, b, h = max(2, int(n * rise)), max(2, int(n * fall)), max(2, min(secs(halt), n // 4))
    s = np.ones(n)
    s[:a] = 1.0 - (1.0 - np.linspace(0.0, 1.0, a)) ** 6
    s[n - b:] = np.linspace(1.0, stop, b)
    s[n - h:] *= np.linspace(1.0, 0.0, h) ** 0.7
    return s


def motor(speed, max_hz, rng, stator=0.7, brush=0.9, rotor=0.12, tube=0.2):
    """Farnell's electric motor [S1][S2]: one speed curve (0 to 1) drives the pitch, the level and the brightness together.
    Brush noise is noise round 4 kHz scaled by speed to the fourth power; the stator gives two soft pulses per turn (strong
    even harmonics); the body is a 178 Hz tone bent by the turning, with its lows removed."""
    n = len(speed)
    t = np.arange(n) / SR
    drive = np.cumsum(speed * max_hz) / SR
    on = np.clip(speed * 30.0, 0.0, 1.0)
    rot = bpq(rng.uniform(-1.0, 1.0, n), 4000.0, 1.0) * brush * (speed ** 4 + rotor * on)
    st = (1.0 / (1.0 + np.cos(TAU * drive) ** 2) - 0.75) * stator * on * np.clip(speed, 0.0, 1.0) ** 0.5
    body = d.hp(d.hp(np.cos(TAU * (np.sin(TAU * 178.0 * t) + drive)), 180.0, 1), 180.0, 1) * tube * speed
    return rot + st + body


def gear_whine(speed, mesh, rng, harm=(0.0, -6.0, -10.0, -14.0), teeth=24, side=0.2):
    """Gear whine: a tone at the tooth-mesh frequency (turning speed x tooth count) and its harmonics, so the pitch follows
    the speed. A once-per-turn error gives it sidebands; the upper harmonics come in as it speeds up [S24]."""
    ph = np.cumsum(speed * mesh) / SR
    wob = 1.0 + side * np.sin(TAU * ph / teeth + rng.uniform(0.0, TAU))
    y = sum(d.db(g) * np.sin(TAU * k * ph + rng.uniform(0.0, TAU)) * np.clip(speed, 0.0, 2.0) ** (0.6 * (k - 1)) for k, g in enumerate(harm, 1))
    return y * wob * np.clip(speed, 0.0, 2.0) ** 0.8


def clunk(rng, f=110.0, seconds=0.09, click=1.0, metal=0.0):
    """The stop at the end of a move: a low knock whose pitch drops, a click, and a little metal if wanted."""
    m = secs(seconds)
    tt = np.arange(m) / SR
    y = d.sine(f * (1.0 + 0.6 * np.exp(-tt / 0.008))) * d.perc(m, 0.001, seconds)
    y = y + 0.5 * click * d.hp(rng.standard_normal(m), 2500.0, 2) * np.exp(-tt / 0.0015)
    if metal:
        y = y + metal * d.modal([f * 6.3, f * 9.7, f * 15.2], [seconds * 0.8, seconds * 0.5, seconds * 0.3], [1.0, 0.6, 0.4], m, rng, 0.9)
    return y


def fan_pulse(freq, n, sharp=6.0):
    """Farnell's fan blade [S5]: a train of soft pulses shaped 1 / (1 + x^2), one per blade passing."""
    ph = (np.cumsum(np.broadcast_to(np.asarray(freq, dtype=float), (n,))) / SR) % 1.0
    return 1.0 / (1.0 + (sharp * (ph - 0.5) * 2.0) ** 2)


# ================================================================ magic_spell
@preset("magic_spell", "8-bit fire", "8-bit", "feedback", level=-22.0, heard="kept", use="Casting a fire spell in an 8-bit game")
def magic_spell_fire_8bit(rng):
    """Only what an 8-bit console has. Cast (12 frames): the noise channel's rate steps up from 1.2 to 9 kHz while its
    volume steps up. Release (36 frames): noise rate steps down from 14 kHz to 500 Hz as the 4-bit volume falls, with a
    25 % pulse that drops from 220 Hz and flickers between two pitches each frame (the crackle). sfxr-type slide and
    noise parameters [S25][S26]; values [I]. The sync point is the release, 0.2 s in."""
    c, r = 12, 36
    rate = frames(np.concatenate([np.geomspace(1200.0, 9000.0, c), np.geomspace(14000.0, 500.0, r)]))
    vol = frames(np.concatenate([np.linspace(0.2, 0.7, c), np.linspace(1.0, 0.0, r) ** 1.3]))
    nz = chip_noise(len(rate), rng, rate) * vol4(vol)
    f = np.geomspace(220.0, 55.0, r) * np.where(np.arange(r) % 2 == 0, 1.0, 1.26)
    pul = np.concatenate([np.zeros(c * FRAME), d.square(frames(f), width=0.25) * vol4(frames(np.linspace(0.6, 0.0, r)))])
    return chip_out(nz + 0.6 * pul), {"hit": c / 60.0, "start": 0.0}


@preset("magic_spell", "8-bit heal", "8-bit", "feedback", level=-23.0, heard="kept", use="Healing a character in an 8-bit game")
def magic_spell_heal_8bit(rng):
    """Square waves and the triangle only. Cast (16 frames): a 12.5 % pulse climbing C major two frames a note. Release
    (34 frames): a 50 % pulse cycling C7 E7 G7 one frame each (the chip's way to play a chord), a second pulse holding C6
    with stepped vibrato, the triangle on C4, volumes stepping down. sfxr-type arpeggio and vibrato [S25]; notes [I].
    The sync point is the start of the chord trill, not the first note."""
    c, r = 16, 34
    up = np.repeat(mtof(np.array([60.0, 64, 67, 72, 76, 79, 84, 88])), 2)
    lead = d.square(frames(np.concatenate([up, mtof(np.array([96.0, 100, 103]))[np.arange(r) % 3]])),
                    width=np.concatenate([np.full(c * FRAME, 0.125), np.full(r * FRAME, 0.5)]))
    lead = lead * vol4(frames(np.concatenate([np.linspace(0.4, 0.7, c), np.linspace(1.0, 0.0, r) ** 0.8])))
    vib = mtof(84.0 + 0.25 * np.array([0, 1, 0, -1])[np.arange(r) % 4])
    hold = np.concatenate([np.zeros(c * FRAME), d.square(frames(vib), width=0.25) * vol4(frames(np.linspace(0.6, 0.0, r)))])
    bass = np.concatenate([np.zeros(c * FRAME), tri4(np.full(24 * FRAME, mtof(60))) * 0.6, np.zeros((r - 24) * FRAME)])
    return chip_out(lead + 0.6 * hold + bass), {"hit": c / 60.0, "start": 0.0}


@preset("magic_spell", "8-bit dark", "8-bit", "feedback", level=-22.0, heard="kept", use="Casting a dark curse in an 8-bit game")
def magic_spell_dark_8bit(rng):
    """Two 25 % pulses 2 % apart (so they beat) and the noise channel. Cast (18 frames): pitch steps down by semitones from
    A2 while the volume ramps up three times and cuts, the chip's version of a reversed sound. Release (30 frames): the
    pair flips between D#2 and A2 (a tritone) every two frames over slow noise rumble, volume stepping down. Values [I].
    The sync point is the release, 0.3 s in."""
    c, r = 18, 30
    fall = mtof(45.0 - np.arange(c) // 3)
    tri = mtof(np.where((np.arange(r) // 2) % 2 == 0, 39.0, 45.0))
    f = frames(np.concatenate([fall, tri]))
    vol = frames(np.concatenate([np.tile(np.linspace(0.15, 0.8, 6), 3), np.linspace(1.0, 0.0, r) ** 0.9]))
    pair = (d.square(f, width=0.25) + d.square(f * 1.02, width=0.25)) * 0.5 * vol4(vol)
    nz = np.concatenate([np.zeros(c * FRAME), chip_noise(r * FRAME, rng, 320.0) * vol4(frames(np.linspace(0.7, 0.0, r)))])
    return chip_out(pair + 0.5 * nz), {"hit": c / 60.0, "start": 0.0}


# ================================================================ shield
@preset("shield", "8-bit shield up", "8-bit", "feedback", level=-22.0, heard="kept", use="Raising a shield or power-up in an 8-bit game")
def shield_on_8bit(rng):
    """What a console chip would do [I]: a 2-frame noise blip, a 25 % pulse stepping up from 110 to 880 Hz in 15 frames,
    then a 50 % pulse on 110 Hz with a stepped one-semitone vibrato at 7.5 Hz, volume stepping down over 0.9 s, with the
    triangle an octave below."""
    c, r = 15, 54
    f = frames(np.concatenate([np.geomspace(110.0, 880.0, c), 110.0 * 2.0 ** (np.array([0, 1, 1, 0, 0, -1, -1, 0])[np.arange(r) % 8] / 12.0)]))
    w = np.concatenate([np.full(c * FRAME, 0.25), np.full(r * FRAME, 0.5)])
    lead = d.square(f, width=w) * vol4(frames(np.concatenate([np.linspace(0.5, 1.0, c), np.linspace(0.8, 0.0, r) ** 0.7])))
    low = np.concatenate([np.zeros(c * FRAME), tri4(np.full(40 * FRAME, 55.0)) * 0.5, np.zeros((r - 40) * FRAME)])
    nz = np.zeros(len(f))
    nz[:2 * FRAME] = chip_noise(2 * FRAME, rng, 9000.0) * 0.6
    return chip_out(lead + low + nz)


# ================================================================ ship_engine
JET = ((3097.0, 0.25), (4495.0, 0.25), (5588.0, 1.0), (7471.0, 0.4), (11000.0, 0.4))      # Farnell's turbine partials and their mix [S4]


@preset("ship_engine", "engine room, loop", "cinematic", "bed", level=-25.0, heard="kept", loops=True,
        use="Under a starship engine-room scene; deep and slow")
def ship_engine_room_loop(rng):
    """Four pairs of low tones a fraction of a hertz apart (55 and 55.25, 82.5 and 82.69, 110 and 110.31, 165 and 165.44
    Hz), so the drone swells every 4, 5.3, 3.2 and 2.3 s, pushed through soft clipping so harmonics reach small speakers,
    since a pure sub vanishes there. With it: a 40 to 160 Hz rumble drifting slowly, a band of machinery noise that comes
    and goes, both 15 to 20 dB under the drone so the bed stays tonal, and Farnell's five turbine partials [S4] scaled down
    ten times (310 to 1100 Hz), faint. 16 s loop in a hard room. Pitches [I]."""
    x = sum(v * d.db(ENGINE_ROOM_MIX[k]) for k, v in _engine_room_layers(rng).items())
    return loop_out(croom(x, t60=1.6, mix=0.2, bright=0.3, seed=int(rng.integers(1 << 30))))


ENGINE_ROOM_MIX = {"drone": 0.0, "rumble": -13.5, "mach": -20.5, "whine": -26.0}     # noise close under the drone made the bed read as noise


def _engine_room_layers(rng):
    T = 16.0
    n = secs(T)
    t = np.arange(n) / SR
    drone = sum(a * np.sin(TAU * (fit(f, T) * t + rng.random())) for f, a in
                ((55.0, 0.7), (55.25, 0.7), (82.5, 0.8), (82.6875, 0.8), (110.0, 0.8), (110.3125, 0.8), (165.0, 0.35), (165.4375, 0.35)))
    drone = cfilt(np.tanh(drone * 1.5), lambda f: 0.35 + chp(f, 90.0, 1))      # lean on the harmonics: without this 70 % of the energy sat below 60 Hz
    rumble = cnoise(n, rng, lo=40.0, hi=160.0) * cslow(n, rng, 0.3, 0.5, 1.0)
    mach = cnoise(n, rng, lo=200.0, hi=900.0, tilt=-3.0) * cslow(n, rng, 0.5, 0.45, 1.0)
    whine = sum(a * np.sin(TAU * (fit(f / 10.0, T) * t + rng.random())) * cslow(n, rng, 0.5, 0.5, 1.0) for f, a in JET)
    return {"drone": d.stereo(unit(drone)), "rumble": d.stereo(rumble), "mach": cwiden(mach, rng, 0.8), "whine": cwiden(unit(whine), rng, 0.8)}


@preset("ship_engine", "8-bit engine drone, loop", "8-bit", "bed", level=-25.0, heard="kept", loops=True,
        use="A spaceship flying in an 8-bit game; engine bed")
def ship_engine_8bit_drone(rng):
    """A console ship's engine [I]: a 25 % pulse stepping 58.5, 60, 61.5, 60 Hz two frames each (a stepped wobble 7.5
    times a second, under a semitone so it does not read as an alarm), the triangle on 30 Hz, and the noise channel at a
    slow 400 Hz rate pulsing in volume every four frames. Pitches are chosen so the pattern closes on whole cycles: the
    8 s loop is exact."""
    nf = 480
    f = frames(np.tile([58.5, 58.5, 60.0, 60.0, 61.5, 61.5, 60.0, 60.0], nf // 8))
    pul = d.square(f, width=0.25) * (10.0 / 15.0)
    tri = tri4(np.full(len(f), 30.0)) * 0.7
    nz = chip_noise(len(f), rng, 400.0) * frames(np.tile(np.array([6.0, 4.0, 3.0, 2.0]) / 15.0, nf // 4))
    return loop_out((pul + tri + nz) * 0.5)


@preset("ship_engine", "engine core throb, loop", "sci-fi", "bed", level=-25.0, heard="kept", loops=True,
        use="Under a scene beside a starship's reactor or engine core")
def ship_engine_core_throb(rng):
    """Tones that beat under a filter that breathes, after the engine notes [S24]: 'engineering = deeper generator',
    'transporter = power throb'. Two saws a quarter hertz apart on 55 Hz and one on the octave, under a low-pass that
    opens from 400 to about 1200 Hz on each throb, 1.5 throbs a second [I], each throb a little deeper or shallower on a
    slow random curve, with a 55 Hz sine and soft clipping for small speakers. No noise. 8 s loop in a small hard room,
    built to repeat exactly."""
    T = 8.0
    n = secs(T)
    t = np.arange(2 * n) / SR
    depth = np.tile(cslow(n, rng, 0.4, 0.55, 1.0), 2)
    throb = (0.5 - 0.5 * np.cos(TAU * (12.0 / T) * t)) ** 3 * depth
    saws = d.saw(fit(55.0, T), 2 * n, rng.random()) + d.saw(fit(55.25, T), 2 * n, rng.random()) + 0.6 * d.saw(fit(110.5, T), 2 * n, rng.random())
    y = d.sweep(saws, "lp", 400.0 * 2.0 ** (1.6 * throb), q=1.2) * (0.7 + 0.3 * throb)
    y = d.saturate(pk(pk(y) + 0.3 * d.sine(fit(55.0, T), 2 * n)), 1.5)[n // 2:n // 2 + n]     # one period from the middle: the filter has settled and the clipper's edges fall outside
    return loop_out(croom(y, t60=1.2, mix=0.2, bright=0.3, seed=int(rng.integers(1 << 30))))


# ================================================================ ship_interior
# Octave-band levels (63 Hz to 14 kHz, dB) of indoor moving air, not fitted to a recording. AIR follows the skill's
# `room` recipe, which passed by ear: a mid hush from about 180 Hz to 2 kHz. Air that falls steadily from 63 Hz is all
# rumble, the fault the skill's notes record for room tone. AIR_BIG is a large machine close by: more low end. Both [I].
AIR = (-18.0, -6.0, -1.0, 0.0, -1.0, -6.0, -14.0, -24.0, -34.0)
AIR_BIG = (-6.0, -2.0, 0.0, -1.0, -4.0, -9.0, -16.0, -25.0, -34.0)


def cair(n, rng, levels, drift=0.15):
    """Moving air as a loop: noise with the given octave-band levels, lows in the middle, highs different in each ear,
    level wandering slowly."""
    a, b = tint(n, rng, levels), tint(n, rng, levels)
    low = cfilt(a, lambda f: clp(f, 300.0, 1))
    y = np.stack([a, low + cfilt(b, lambda f: chp(f, 300.0, 1))], axis=1)
    return y * (1.0 + drift * cslow(n, rng, 0.15, -1.0, 1.0))[:, None]


def _ship_hum(n, rng, mains=120.0, fan=116.0, power=400.0):
    """The tones of a ship's room: electronics hum on twice the mains frequency with its harmonics, in two copies a hair
    apart so it beats slowly [S15][S19]; a fan tone at the blade-pass frequency (116 Hz for seven blades near 1000 rpm
    [S14][S24]); and a trace of the 400 Hz that aircraft and spacecraft power runs at [S16]."""
    T = n / SR
    t = np.arange(n) / SR
    y = 0.0
    for det in (0.0, 2.0 / T):
        y = y + sum(a * np.sin(TAU * ((fit(mains * k, T) + det * k) * t + rng.random())) for k, a in ((1, 1.0), (2, 0.5), (3, 0.3), (4, 0.2)))
    y = y + 0.8 * sum(a * np.sin(TAU * (fit(fan * k, T) * t + rng.random())) for k, a in ((1, 1.0), (2, 0.4), (3, 0.15))) * cslow(n, rng, 0.5, 0.6, 1.0)
    y = y + 0.1 * np.sin(TAU * fit(power, T) * t) * cslow(n, rng, 0.3, 0.5, 1.0)
    return unit(y)


STATIONS = ((-0.7, 880.0), (-0.3, 1174.7), (0.1, 1568.0), (0.45, 2093.0), (0.8, 2637.0))     # each console has its place and its pitch [I]


def _blip(kind, f, rng):
    """One console sound, soft-edged. Kinds and sizes are guesses [I]: 30-120 ms beeps, a 60 ms rising chirp, bursts of
    6-12 ticks 20-40 ms apart, and a run of held random pitches for telemetry [S21]."""
    def tone(freq, sec):
        m = secs(sec)
        return d.fade(d.sine(freq, m) + 0.15 * d.sine(np.asarray(freq) * 2.0, m), 0.005, min(0.02, sec / 2.0))
    if kind == "beep":
        return tone(f, rng.uniform(0.03, 0.12))
    if kind == "double":
        return np.concatenate([tone(f, 0.06), np.zeros(secs(0.05)), tone(f, 0.06)])
    if kind == "chirp":
        return tone(d.glide(secs(0.06), f * 0.5, f), 0.06)
    if kind == "ticks":
        gap = rng.uniform(0.02, 0.04)
        return np.concatenate([d.pad_to(tone(f * 1.5, 0.004), secs(gap)) for _ in range(int(rng.integers(6, 13)))])
    if kind == "telemetry":
        notes = f * 2.0 ** (rng.choice([0, 2, 4, 7, 9, 12], int(rng.integers(8, 15))) / 12.0)
        return np.concatenate([tone(v, 0.025) for v in notes])
    raise ValueError(kind)


def _console(n, rng, mean_gap, kinds):
    """Console sounds at uneven times: each gap is random (never under 0.4 s), because evenly spaced blips become a
    metronome [S19]. The loop's last gap is left open too, so the join is as uneven as the rest."""
    out = np.zeros((n, 2))
    t = rng.uniform(0.3, mean_gap)
    while t < n / SR - 0.8:
        pos, f = STATIONS[int(rng.integers(len(STATIONS)))]
        ev = _blip(str(rng.choice(kinds)), f, rng)
        cput(out, d.lp(ev, 6000.0, 1), secs(t), pos, rng.uniform(0.6, 1.0))
        t += len(ev) / SR + max(0.4, rng.exponential(mean_gap))
    return out


def _bumps(n, rng, count):
    """Rare, very low metallic bumps somewhere in the hull [S24]."""
    out = np.zeros((n, 2))
    for _ in range(count):
        f = rng.uniform(90.0, 150.0)
        b = d.modal([f, f * 1.62, f * 2.79, f * 4.1], [0.5, 0.35, 0.2, 0.1], [1.0, 0.6, 0.3, 0.15], secs(0.6), rng, 0.2)
        cput(out, b, int(rng.integers(n)), rng.uniform(-0.6, 0.6), rng.uniform(0.5, 1.0))
    return out


# Each interior is built as named layers and mixed by a table of dB (mix_loop), so the air can be measured against the
# hum and the consoles: in a bed the air sits far under the sounds that make the place, or the bed is heard as noise.
# The air layer has loudness 1 (rms) before its gain, the hum too; event layers have peak 1.
def _bridge_layers(rng):
    n = secs(18.0)
    return {"air": cair(n, rng, AIR), "hum": d.stereo(_ship_hum(n, rng)),
            "con": pk(croom(_console(n, rng, 1.8, ["beep", "beep", "double", "chirp", "ticks", "telemetry"]), t60=0.5, mix=0.25, bright=0.5, seed=3)),
            "bumps": pk(croom(_bumps(n, rng, 2), t60=1.4, mix=0.4, bright=0.2, seed=4))}


BRIDGE_MIX = {"air": -30.0, "hum": -12.0, "con": 6.0, "bumps": 2.0}


@preset("ship_interior", "bridge, loop", "sci-fi", "bed", level=-25.0, heard="kept", loops=True,
        use="Under a scene on a starship bridge; calm consoles")
def ship_interior_bridge_loop(rng):
    """The layers of a hand-built bridge bed (two tones plus noise for hum and ventilation, hand-placed blips [S19]) with
    physics for the tones: 120 Hz electronics hum and harmonics in two copies that beat [S15], a 116 Hz fan blade tone
    [S14], a trace of 400 Hz [S16]. Console sounds from five 'stations', each with its own place and pitch, at random
    gaps averaging 1.8 s (plus the 0.4 s floor) and never under 0.4 s: single and double beeps, rising chirps, tick
    bursts and telemetry runs. Two low hull bumps per loop [S24]. The air sits 17 dB under the hum, and in the beeps'
    band (0.7 to 4 kHz) a typical beep stands 21 dB over it. The 116 Hz fan tone beats against the 120 Hz hum 4 times a
    second. 18 s, built to repeat exactly."""
    return mix_loop(_bridge_layers(rng), BRIDGE_MIX)


def _cabin_layers(rng):
    n = secs(16.0)
    dark = tuple(v - 6.0 * max(0.0, np.log2(c / 500.0)) for v, c in zip(AIR, (63, 125, 250, 500, 1000, 2000, 4000, 8000, 14000)))
    return {"air": cair(n, rng, dark, drift=0.25), "hum": d.stereo(_ship_hum(n, rng, power=400.0)),
            "bumps": pk(croom(_bumps(n, rng, 1), t60=1.6, mix=0.5, bright=0.15, seed=5))}


CABIN_MIX = {"air": -33.0, "hum": -17.0, "bumps": -3.0}


@preset("ship_interior", "cabin, loop", "sci-fi", "bed", level=-28.0, heard="kept", loops=True,
        use="Under a quiet scene in a starship cabin or corridor")
def ship_interior_cabin_loop(rng):
    """The bridge bed without consoles: the ship's hum and one distant hull bump are the room, with the air an octave
    darker (highs pulled down 6 dB per octave above 500 Hz) and 15 dB under the hum. The hum beats 4 times a second
    (the 116 Hz fan against the 120 Hz mains). 16 s loop."""
    return mix_loop(_cabin_layers(rng), CABIN_MIX)


@preset("ship_interior", "red alert, loop", "sci-fi", "bed", level=-22.0, heard="kept", loops=True,
        use="A starship under attack, alarm whooping behind the dialogue")
def ship_interior_red_alert_loop(rng):
    """The bridge bed plus [I]: an alarm every 2 s (a saw and pulse sweeping 420 to 980 Hz in 0.62 s, filtered, in the
    room; an original whoop in the style of TV starship alerts), a low pair of tones a semitone apart for unease, and
    console sounds at half the bridge's mean gap with more tick bursts. The air sits 17 dB under the hum; in the 0.7 to
    4 kHz band a typical console sound stands 16 dB and the alarm 26 dB over it. 16 s loop holding eight alarm cycles."""
    return mix_loop(_red_alert_layers(rng), RED_ALERT_MIX)


def _red_alert_layers(rng):
    T = 16.0
    n = secs(T)
    t = np.arange(n) / SR
    air, hum = cair(n, rng, AIR), d.stereo(_ship_hum(n, rng))
    m = secs(0.62)
    f = d.glide(m, 420.0, 980.0, 0.8)
    whoop = d.fade(d.sweep(d.saw(f) * 0.6 + d.square(f, width=0.3) * 0.4, "lp", f * 3.5, q=2.0), 0.02, 0.06)
    alarm = np.zeros((n, 2))
    for k in range(8):
        cput(alarm, whoop, secs(2.0 * k), 0.0, 1.0)
    alarm = croom(alarm, t60=0.9, mix=0.3, bright=0.4, seed=6)
    tense = (np.sin(TAU * fit(116.54, T) * t) + np.sin(TAU * fit(123.47, T) * t)) * cslow(n, rng, 0.4, 0.5, 1.0)
    con = croom(_console(n, rng, 0.9, ["beep", "double", "ticks", "ticks", "telemetry", "chirp"]), t60=0.5, mix=0.25, bright=0.5, seed=3)
    return {"air": air, "hum": hum, "alarm": pk(alarm), "tense": d.stereo(unit(np.tanh(tense))), "con": pk(con)}


RED_ALERT_MIX = {"air": -30.0, "hum": -12.0, "alarm": 5.0, "tense": -8.0, "con": 6.0}


@preset("ship_interior", "1960s TV bridge, loop", "retro-tech", "bed", level=-24.0, heard="kept", loops=True,
        use="Under a scene on a 1960s-TV-style starship bridge")
def ship_interior_bridge_retro_loop(rng):
    """An original bed in the style of 1960s television starship bridges. Blips from two square waves interfering (one
    bending the other), as the hand-built bridge bed was made [S19]; three bursts of 'computer working' burble, a sine
    stepped to a random pitch 12 times a second (the sample-and-hold trick of film robot voices [S21]); relay ticks; and
    a soft two-note falling sensor chirp every 3 s, regular on purpose. Over the same air and hum, the air 19 dB under
    the hum; in the 0.4 to 3 kHz band a typical blip stands 26 dB over the air. 18 s loop. Timings [I]."""
    return mix_loop(_retro_layers(rng), RETRO_MIX)


def _retro_layers(rng):
    T = 18.0
    n = secs(T)
    air, hum = cair(n, rng, AIR), d.stereo(_ship_hum(n, rng, mains=120.0, fan=96.0))
    ev = np.zeros((n, 2))
    m = secs(0.09)
    for k in range(6):                                                  # the scanner: two falling notes, every 3 s
        chirp = np.concatenate([d.fade(d.sine(d.glide(m, f, f * 0.84)), 0.004, 0.03) for f in (1480.0, 1245.0)])
        cput(ev, chirp, secs(3.0 * k + 0.4), -0.2, 0.6)
    for start in np.sort(rng.uniform(0.0, T, 3)):                       # bursts of burble
        steps = int(rng.uniform(1.5, 2.5) * 12.0)
        notes = 600.0 * 2.0 ** rng.uniform(0.0, 2.0, steps)
        bur = d.fade(d.sine(np.repeat(notes, secs(1.0 / 12.0))), 0.01, 0.05)
        cput(ev, bur, secs(start), rng.uniform(-0.8, 0.8), 0.35)
    t = rng.uniform(0.5, 2.0)
    while t < T - 0.8:                                                  # interfering squares and relay ticks, hand-random
        k = secs(rng.uniform(0.05, 0.16))
        f = rng.choice([440.0, 660.0, 990.0, 1320.0])
        if rng.random() < 0.6:
            x = d.fade(d.square(f * (1.0 + 0.3 * d.square(f * rng.choice([0.5, 1.5, 2.02]), k)), width=0.5), 0.004, 0.02) * 0.35
        else:
            x = np.concatenate([d.pad_to(clunk(rng, 900.0, 0.012, click=2.0), secs(rng.uniform(0.04, 0.09))) for _ in range(int(rng.integers(2, 6)))]) * 0.5
        cput(ev, d.lp(x, 4500.0, 1), secs(t), rng.uniform(-0.9, 0.9), rng.uniform(0.4, 1.0))
        t += len(x) / SR + max(0.4, rng.exponential(1.8))
    return {"air": air, "hum": hum, "ev": pk(croom(ev, t60=0.45, mix=0.2, bright=0.4, seed=7))}


RETRO_MIX = {"air": -30.0, "hum": -10.0, "ev": 6.0}


# ================================================================ servo
def _servo_move(rng, seconds, mesh, peak=1.0, harm=(0.0, -6.0, -10.0, -14.0), noise=1.0, housing=1800.0, dip=0.0):
    """One servo move: Farnell's motor [S1] and a gear whine at the tooth-mesh frequency [S24], both driven by one speed
    curve so pitch, level and brightness move together; a housing resonance on top [S24]. The motor and the gears are
    one shaft train, so the motor's pulses sit an octave under the whine and not at an unrelated pitch."""
    n = secs(seconds)
    sp = move_speed(n) * peak * (1.0 + 0.04 * cslow(n, rng, 6.0, -1.0, 1.0))                   # the load makes the speed a little uneven
    sp = sp * (1.0 - dip * d.bell_curve(n, 0.5, 0.07))                                         # a two-stage move slows to a crawl mid-way
    y = gear_whine(sp, mesh, rng, harm) * 0.6 + motor(sp, mesh / 4.0, rng) * 0.5 * noise
    return y + 0.5 * bpq(y, housing, 2.0)


@preset("servo", "one short move", "sci-fi", "foley", level=-21.0, heard="kept", use="A robot turns its head or moves one joint")
def servo_move_short(rng):
    """Farnell's electric motor [S1] (brush noise round 4 kHz scaled by speed to the fourth power, two stator pulses per
    turn, a 178 Hz body) plus a gear whine at the tooth-mesh frequency with harmonics at -6, -10 and -14 dB [S24], both
    on one speed curve: Farnell's fast rise over the first 40 % of the move, then slowing in a straight line to a third
    of full speed and stopping dead. Whine peaks at 620 Hz [I]. It ends on a click and a 110 Hz knock, not a fade, with
    70 ms of holding buzz after [S24]. A speed held flat for most of the move draws ruler-flat lines and sounds like a
    synth tone. 'stop' marks the knock, 0.38 s in."""
    move = 0.38
    y = _servo_move(rng, move, 620.0)
    hold = d.fade(d.square(310.0, secs(0.07), width=0.15) * 0.05, 0.002, 0.04)
    x = d.layer([(pk(y), 0, 0), (clunk(rng, 400.0, 0.012, click=1.5), 0, -14), (clunk(rng, 110.0, 0.07, click=1.0, metal=0.2), move - 0.004, -5),
                 (d.lp(hold, 3000.0, 1), move, 0)])
    out = d.reverb(x, t60=0.25, mix=0.08, bright=0.6, seed=int(rng.integers(1 << 30)))
    return d.finish(out, fade_out=0.02, tail_db=-50.0), {"start": 0.0, "stop": move}


@preset("servo", "robot arm, four moves", "sci-fi", "foley", level=-21.0, heard="kept", use="A robot arm working through a task, several moves")
def servo_arm_sequence(rng):
    """The same motor and gear model as the short move [S1][S24], four times: a long reach (0.55 s), a short correction
    at 70 % speed, a slow two-stage move, a quick snap; each ends on its own click and knock, the last one heavier.
    Different joints have different gearing, so each move has its own mesh pitch (520 to 760 Hz [I]). A mark at each
    move's start, so a move can be cut out to match what is seen: the whine's length must match the movement [S24]."""
    plan = ((0.0, 0.55, 560.0, 1.0), (0.72, 0.2, 760.0, 0.7), (1.1, 0.8, 520.0, 0.8), (2.15, 0.26, 700.0, 1.1))
    parts, marks = [], {}
    for i, (at, dur, mesh, peak) in enumerate(plan):
        y = _servo_move(rng, dur, mesh, peak=peak, dip=0.7 if i == 2 else 0.0)
        parts += [(pk(y) * peak, at, -1), (clunk(rng, 100.0 + 20.0 * i, 0.07, click=1.0, metal=0.2), at + dur - 0.004, -6 if i < 3 else -2)]
        marks[f"move{i + 1}"] = at
    out = d.reverb(d.layer(parts), t60=0.3, mix=0.1, bright=0.6, seed=int(rng.integers(1 << 30)))
    return d.finish(out, fade_out=0.02, tail_db=-50.0), marks


@preset("servo", "robot eye zip", "sci-fi", "foley", level=-25.0, heard="kept", use="A robot's eye or camera lens focusing")
def servo_eye_zip(rng):
    """A 110 ms move of a very small, fast motor: the gear whine alone, peaking at 2600 Hz with speed rising and falling
    as a hump (a lens racking and settling), almost no brush noise, and a 3 ms tick at the stop. Size mapped to pitch
    [I]."""
    n = secs(0.11)
    sp = d.bell_curve(n, 0.45, 0.22) * (1.0 + 0.03 * cslow(n, rng, 20.0, -1.0, 1.0))
    y = gear_whine(sp, 2600.0, rng, harm=(0.0, -9.0, -16.0), teeth=12, side=0.3) + 0.15 * motor(sp, 600.0, rng)
    x = d.layer([(pk(y), 0, 0), (clunk(rng, 1200.0, 0.006, click=2.0), 0.105, -10)])
    return d.finish(x, fade_out=0.004, tail_db=-50.0)


@preset("servo", "cute small robot", "cartoon", "foley", level=-22.0, heard="kept", use="A cute little robot moves and chirps")
def servo_cute_robot(rng):
    """'A motor that sounds cute' was the director's note for a famous film robot, whose motors were soft and tailored to
    the speed of each move [S12][S24]. Here: a nearly pure whine (harmonics 14 and 24 dB down) with a 9 Hz wobble that
    climbs from about 700 to 1000 Hz and in its last 150 ms flicks up to 1650 Hz like a question (cut off at speed, not
    slowed), very little brush noise, a soft tick, then three quick sine notes at stepped random-looking pitches, the
    sample-and-hold trick of film robot voices [S21]. 'stop' marks the end of the move; cut at 0.62 s to keep only the
    motor."""
    move = 0.6
    n = secs(move)
    x = np.linspace(0.0, 1.0, n)
    flick = np.clip((x - 0.74) / 0.24, 0.0, 1.0) ** 2
    sp = (1.0 - (1.0 - np.clip(x / 0.2, 0.0, 1.0)) ** 6) * (0.45 + 0.2 * np.sin(np.pi * np.minimum(x / 0.74, 1.0) / 2.0) + 0.45 * flick) * (1.0 + 0.02 * np.sin(TAU * 9.0 * x * move))
    y = gear_whine(sp, 1500.0, rng, harm=(0.0, -14.0, -24.0), teeth=16, side=0.12) + 0.08 * motor(sp, 300.0, rng)
    y = d.fade(y, 0.0, 0.012)                                          # it stops by going quiet at speed: slowing down first would take the flick back
    notes = np.concatenate([d.fade(d.sine(f, secs(0.055)) + 0.2 * d.sine(f * 2.0, secs(0.055)), 0.004, 0.012) for f in (1760.0, 2637.0, 2093.0)])
    parts = [(pk(y), 0, 0), (clunk(rng, 500.0, 0.02, click=0.6), move - 0.003, -12), (notes, move + 0.08, -6)]
    out = d.reverb(d.layer(parts), t60=0.3, mix=0.1, bright=0.6, seed=int(rng.integers(1 << 30)))
    return d.finish(out, fade_out=0.03, tail_db=-50.0), {"start": 0.0, "stop": move}


@preset("servo", "stepper motor", "retro-tech", "foley", level=-22.0, heard="kept", use="An old printer, plotter or disk drive at work")
def servo_stepper(rng):
    """A stepper is buzzy ticking where a servo is a smooth whine [S24]. One short resonance per step (a 1.4 and 3.1 kHz
    ping over a 220 Hz frame knock, 12 ms), with the step rate running 30 to 120 to 30 steps a second over 1.4 s [I]. It
    stops on a step, with no fade."""
    total = 1.4
    n = secs(total)
    x = np.linspace(0.0, 1.0, n)
    rate = 30.0 + 90.0 * np.clip(np.minimum(x, 1.0 - x) / 0.3, 0.0, 1.0) ** 0.8
    ph = np.cumsum(rate) / SR
    at = np.nonzero(np.diff(np.floor(ph), prepend=0.0) > 0)[0]
    imp = np.zeros(n)
    imp[at] = 1.0 + 0.15 * rng.standard_normal(len(at))
    m = secs(0.03)
    step = d.modal([1400.0, 3100.0, 220.0, 5200.0], [0.012, 0.008, 0.02, 0.005], [1.0, 0.6, 1.2, 0.3], m, rng, 0.9)
    y = signal.fftconvolve(imp, step)[:n + m]
    return d.finish(d.reverb(y, t60=0.2, mix=0.08, bright=0.6, seed=int(rng.integers(1 << 30))), fade_out=0.01, tail_db=-50.0)


# ================================================================ machine_hum
# Levels (dB) of the hum partials of a real transformer house against their frequency, and the octave-band levels of the air
# round it. Measured on a public-domain field recording (Internet Archive, radio aporee item 33854_38945; a 50 Hz site).
# Harmonics that did not stand out of the recording's floor are entered at -40.
TRANSFORMER_HZ = (100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 2000, 2400, 2600)
TRANSFORMER_DB = (-16.1, -12.1, -9.1, -7.9, -6.7, -22.6, -3.6, -23.9, -24.4, -26.2, -20.4, -20.0, -27.9, -40.0, -34.1, -29.3, -40.0, -20.1,
                  -30.5, -40.0, -34.5, -33.5)
TRANSFORMER_AIR = (-30.0, -30.0, -30.0, -28.0, -26.0, -22.0, -29.0, -29.0, -30.0)


@preset("machine_hum", "transformer hum, loop", "realistic", "bed", level=-29.0, heard="kept", loops=True,
        use="A quiet electrical hum under a scene; substation, lab, basement")
def machine_hum_transformer(rng):
    """A transformer hums at twice the line frequency: 120 Hz on a 60 Hz supply, with harmonics [S15][S16]. The level of
    each harmonic is read off a field recording of a transformer house [M] (a 50 Hz site: 100 Hz and up) at the
    harmonic's own frequency, so the loudness by band matches while the pitches are those of a 60 Hz country. In the
    recording the fundamental is not the loudest (300 to 700 Hz stand 4 to 12 dB above it, with a peak near 700 Hz) and
    the level is steady, so each partial drifts under 1 dB. For a bed every partial from 300 Hz up is cut 12 dB, so the
    120 and 240 Hz tones lead and it is a soft hum rather than a buzz. A faint broadband floor has the recording's levels
    above 2 kHz [M], 15 dB under the partials at 1 to 4 kHz. 10 s loop. The skill's `bed` hum is built on 60 Hz with
    falling harmonics."""
    return mix_loop(_transformer_layers(rng), TRANSFORMER_MIX)


TRANSFORMER_BUZZ_CUT = 12.0                                                   # dB off every partial from 300 Hz up: at the recording's levels they are heard as a buzz
TRANSFORMER_MIX = {"core": 0.0, "air": -26.0}                                 # with the buzz cut, -26 keeps the air 15 dB under the partials at 1-4 kHz


def _transformer_layers(rng):
    T = 10.0
    n = secs(T)
    t = np.arange(n) / SR
    chans = []
    for _ in range(2):
        y = 0.0
        for k in range(1, 19):
            f = 120.0 * k
            g = np.interp(np.log(f), np.log(TRANSFORMER_HZ), TRANSFORMER_DB) - TRANSFORMER_BUZZ_CUT * (f >= 300.0)
            y = y + d.db(g) * np.sin(TAU * (fit(f, T) * t + rng.random())) * cslow(n, rng, 0.2, 0.92, 1.0)
        chans.append(y)
    core = np.stack(chans, axis=1)
    core = 0.6 * core + 0.4 * core.mean(axis=1, keepdims=True)
    air = np.stack([tint(n, rng, TRANSFORMER_AIR), tint(n, rng, TRANSFORMER_AIR)], axis=1)
    return {"core": core / np.sqrt(np.mean(core ** 2)), "air": air}


@preset("machine_hum", "air handler, loop", "realistic", "bed", level=-25.0, heard="kept", loops=True,
        use="Under a scene in a building with big ventilation")
def machine_hum_air_handler(rng):
    """Air: noise shaped to octave-band levels that peak at 250 Hz and fall away above [I], a guess and not fitted to a
    recording. Blade tone at the blade-pass frequency, rpm x blades / 60 [S14]: 12 blades at 900 rpm = 180 Hz, with two
    harmonics, wavering. Blade slap after Farnell's fan [S5]: a 15 Hz train of soft pulses (one per turn) gating noise
    round 700 Hz, lightly. Motor hum on 120 Hz [S15]. Duct rumble below 80 Hz drifting slowly. 16 s loop."""
    T = 16.0
    n = secs(T)
    t = np.arange(n) / SR
    air = cair(n, rng, AIR_BIG, drift=0.1)
    bpf = fit(180.0, T)
    tone = sum(a * np.sin(TAU * (bpf * k * t + rng.random())) * cslow(n, rng, 0.8, 0.5, 1.0) for k, a in ((1, 1.0), (2, 0.45), (3, 0.2)))
    slap = cfilt(cnoise(n, rng), lambda f: cres(f, 700.0, 1.0)) * (fan_pulse(fit(15.0, T), n, sharp=3.0) - 0.3)
    hum = sum(a * np.sin(TAU * (fit(120.0 * k, T) * t + rng.random())) for k, a in ((1, 1.0), (2, 0.4), (3, 0.2)))
    duct = cnoise(n, rng, lo=25.0, hi=80.0) * cslow(n, rng, 0.25, 0.4, 1.0)
    mid = unit(tone) * d.db(-6.0) + unit(hum) * d.db(-14.0) + duct * d.db(-10.0)
    return loop_out(air + d.stereo(mid) + cwiden(unit(slap), rng, 0.5) * d.db(-14.0))


def fan_bank(n, rng, fans, width=2.0):
    """Many small fans at once: each is a narrow band of noise at its blade-pass frequency and two harmonics, so every tone
    wavers by itself and no two beat in a fixed pattern."""
    f = np.fft.rfftfreq(n, 1.0 / SR)
    g = np.zeros(len(f))
    for bpf in fans:
        for k, a in ((1, 1.0), (2, 0.4), (3, 0.2)):
            g += a * np.exp(-0.5 * ((f - bpf * k) / (width * k)) ** 2)
    return unit(np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * g, n))


@preset("machine_hum", "server room, loop", "realistic", "bed", level=-25.0, heard="kept", loops=True,
        use="Under a scene in a server room or data centre")
def machine_hum_server_room(rng):
    """Fifteen small fans, five each left, centre and right, each a narrow band of noise at its own blade-pass frequency
    between 280 and 1150 Hz (seven blades at 2400 to 9900 rpm [S14][S24]) with two harmonics, so the cluster blurs and
    does not form a chord; under a broad rush of air (200 Hz to 8 kHz, falling 4 dB per octave), a trace of 120 Hz from
    power supplies [S15] and a faint 5.2 kHz whine [I]. Higher and hissier than the air handler. 16 s loop."""
    T = 16.0
    n = secs(T)
    t = np.arange(n) / SR
    left, mid, right = (fan_bank(n, rng, rng.uniform(280.0, 1150.0, 5)) for _ in range(3))
    fans = np.stack([left + 0.7 * mid, right + 0.7 * mid], axis=1)
    a, b = cnoise(n, rng, lo=200.0, hi=8000.0, tilt=-4.0), cnoise(n, rng, lo=200.0, hi=8000.0, tilt=-4.0)
    air = np.stack([a, 0.4 * a + 0.9 * b], axis=1) * (1.0 + 0.08 * cslow(n, rng, 0.2, -1.0, 1.0))[:, None]
    psu = sum(g * np.sin(TAU * (fit(120.0 * k, T) * t + rng.random())) for k, g in ((1, 1.0), (2, 0.5), (3, 0.3)))
    coil = cnoise(n, rng, lo=5150.0, hi=5250.0, order=4)
    return loop_out(air + fans * d.db(-7.0) + d.stereo(unit(psu) * d.db(-22.0) + coil * d.db(-34.0)))


# Octave-band levels (63 Hz to 14 kHz, dB) of the broadband part of a real generator heard from a few metres: measured on a
# public-domain field recording (Internet Archive, radio aporee item 61849_71161).
GENERATOR_NOISE = (-20.0, -20.0, -22.0, -28.0, -31.0, -35.0, -38.0, -36.0, -42.0)


@preset("machine_hum", "generator, loop", "realistic", "bed", level=-22.0, heard="kept", loops=True,
        use="A generator running nearby; deep, low rumble")
def machine_hum_generator(rng):
    """Fitted to a field recording of a commercial power generator [M]. Measured there: tones every 18.3 Hz (one engine
    cycle), the strongest at 54.9 Hz, so three cylinders firing 54.9 times a second at about 2200 rpm; partials near 127
    and 146 Hz 9 dB under it and the rest 14 dB or more down; almost everything below 250 Hz (the 500 Hz band is 28 dB
    under the 63 Hz band, 4 kHz 38 dB under). So: a pulse per firing, cut steeply above 75 Hz (the recording's 110 Hz is
    14 dB under its 55 Hz); the difference between the three cylinders through a resonance at 136 Hz, set so the 127 Hz
    partial sits 9 dB under the 55 Hz one; each firing varying 6 %; and a noise floor with the recording's octave-band
    levels, nearly steady as in the recording. No valve clatter or fan hiss: with them it was 20 dB too bright against
    the recording. As dark as the recording, so little of it is left on a phone speaker. 12 s loop."""
    T = 12.0
    n = secs(T)
    cycle = fit(54.9 / 3.0, T)                                              # one engine cycle: three firings
    count = int(round(T * cycle)) * 3
    idx = np.round(np.arange(count) * SR / (3.0 * cycle) + rng.uniform(-8.0, 8.0, count)).astype(int) % n
    wob = 1.0 + 0.06 * rng.standard_normal(count)
    even, uneven = np.zeros(n), np.zeros(n)
    np.add.at(even, idx, wob)                                               # what all three cylinders share: the firing rate and its harmonics
    np.add.at(uneven, idx, np.array([0.33, -0.27, -0.06])[np.arange(count) % 3] * wob)     # how they differ: only the partials between
    main = cfilt(even, lambda f: clp(f, 75.0, 4) * chp(f, 30.0))            # a muffled exhaust: the recording's 110 Hz is 14 dB under its 55 Hz
    side = cfilt(uneven, lambda f: (cres(f, 136.0, 2.5) + 0.05) * clp(f, 200.0, 4) * chp(f, 30.0))
    a_main = np.abs(np.fft.rfft(main)[int(round(3.0 * cycle * T))])
    a_side = np.abs(np.fft.rfft(side)[int(round(7.0 * cycle * T))])
    exhaust = main + side * (a_main / a_side) * d.db(-9.0)                  # measured: the partial at 127 Hz is 9 dB under the one at 55 Hz
    k = secs(0.004)
    env = fold(signal.fftconvolve(even, np.exp(-np.arange(5 * k) / k)), n)
    floor = tint(n, rng, GENERATOR_NOISE) * (0.85 + 0.15 * env / env.mean())     # nearly steady: in the recording the bands above 250 Hz hardly pulse
    y = unit(exhaust) + floor * d.db(-22.0)
    return loop_out(d.stereo(y) + cwiden(cfilt(floor, lambda f: chp(f, 400.0)), rng, 0.6) * d.db(-28.0))


@preset("machine_hum", "8-bit factory, loop", "8-bit", "bed", level=-24.0, heard="kept", loops=True, use="A factory level in an 8-bit game")
def machine_hum_8bit_factory(rng):
    """A console's factory level [I]: a 50 % pulse on 48 Hz that jumps an octave for ten frames of each 40-frame cycle,
    the triangle dropping 96 to 48 Hz on each downbeat, and the noise channel as the machine: a slow-rate thump, a fast
    tick, a mid clank, a tick. Twelve cycles, 8 s; the pitches close on whole cycles so the loop is exact."""
    cyc, reps = 40, 12
    f = frames(np.tile(np.concatenate([np.full(30, 48.0), np.full(10, 96.0)]), reps))
    pul = d.square(f, width=0.5) * (7.0 / 15.0)
    one = np.zeros(cyc * FRAME)
    drop = tri4(frames([96.0, 84.0, 72.0, 60.0, 48.0, 48.0]))
    one[:len(drop)] = drop * 0.8
    tri = np.tile(one, reps)
    rate, vol = np.full(cyc, 2000.0), np.zeros(cyc)
    for start, length, r, v in ((0, 4, 600.0, 1.0), (10, 2, 9000.0, 0.5), (20, 4, 2000.0, 0.8), (30, 2, 9000.0, 0.5)):
        rate[start:start + length] = r
        vol[start:start + length] = v * np.linspace(1.0, 0.4, length)
    nz = chip_noise(len(f), rng, frames(np.tile(rate, reps))) * vol4(frames(np.tile(vol, reps)))
    return loop_out((pul + tri + nz) * 0.5)
