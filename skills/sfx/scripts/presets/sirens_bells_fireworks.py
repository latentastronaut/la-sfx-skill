"""Sirens, bells and fireworks: police, ambulance and air-raid sirens, standing and driving past; church, hand, bike,
boxing-ring, desk and school bells; fireworks from one shell to a finale, near and far; and 8-bit, cartoon and edit
takes among them.

Most are fitted to free recordings (Wikimedia Commons and the Internet Archive, named in each note) and are meant to
pass as the real thing. [S] marks a value a published source states, [M] one measured from a reference recording (used
as a reference only, no samples taken), [K] something remembered and not checked, and [I] a guess. Every layer of a
far sound sits at one distance: quieter by 1/distance and with its top taken off by the air, all together; fireworks,
out in the open, get no echo and no reverb.
"""
import numpy as np
from scipy import signal

import sfx_dsp as d
from sfx_dsp import SR, secs
from sfx_presets import preset, sound

sound("siren", "Siren")
sound("bell", "Bell")
sound("fireworks", "Fireworks")


# ================================================================ helpers
def reson(x, f, q=2.0, gain_db=6.0):
    """A resonant boost at one frequency (a horn's throat, a shell's body): the dry sound plus a band of itself."""
    w = 2 * np.pi * f / SR
    al = np.sin(w) / (2.0 * q)
    b, a = np.array([al, 0.0, -al]) / (1 + al), np.array([1.0, -2 * np.cos(w) / (1 + al), (1 - al) / (1 + al)])
    return x + (d.db(gain_db) - 1.0) * signal.lfilter(b, a, x, axis=0)


def comb(x, delay_s, gain_db):
    """One short reflection added back: the hollow colour of a horn mouth or a nearby wall."""
    k = secs(delay_s)
    y = x.copy()
    y[k:] += x[:-k] * d.db(gain_db)
    return y


def overdrive(x, drive=3.0, over=8):
    """Hard-driven amplifier. Oversampled more than sfx_dsp.saturate, because a swept square folds back as moving whistles at 2x."""
    up = signal.resample_poly(d.lp(x, 9000, 2), over, 1, axis=0)
    return signal.resample_poly(np.tanh(up * drive) / np.tanh(drive), 1, over, axis=0)[:len(x)]


def horn(x, drive=3.0, lo=400.0, hi=3500.0, peak=1200.0):
    """Horn-loudspeaker colour: an overdriven amplifier, then the horn's narrow band, its resonance and its mouth reflection."""
    y = d.lp(d.hp(overdrive(x, drive), lo, 2), hi, 2)
    return comb(reson(y, peak, 2.0, 6.0), 0.0015, -10.0)


def air_cutoff(metres):
    """Where air absorption puts the top of the spectrum: about 8 kHz at 100 m, 1.5 kHz at 2 km [I]."""
    return float(np.clip(8000.0 * (100.0 / np.maximum(metres, 1.0)) ** 0.56, 700.0, 18000.0))


def drift(n, rng, hz):
    """A slow random curve with unit spread, wandering at about `hz`. (sfx_dsp.lp cannot do this: it clamps cutoffs to 10 Hz.)"""
    k = max(4, int(np.ceil(n / SR * hz * 2.0)) + 3)
    y = signal.resample(rng.standard_normal(k), k * 64)[:k * 64]
    y = np.interp(np.linspace(0.0, (k - 3) * 64.0, n), np.arange(len(y)), y)
    return y / (y.std() + 1e-12)


def whole_cycles(f):
    """Nudge a frequency curve so it holds a whole number of waves: a loop cut there has no step in the tone."""
    c = f.sum() / SR
    return f * (round(c) / c)


def middle(x, n, cycles):
    """Cut whole periods out of the middle of a longer periodic render, so echoes of the 'previous' pass are already in the start."""
    return x[n:n + n * cycles]


def wail_curve(n, lo, hi, rise=0.43, kr=1.2, smooth=0.3):
    """One period of an electronic siren's pitch in Hz, starting at the bottom.

    Fitted to pitch tracks of a patrol-car wail and a yelp [M]: the rise is a charging curve in Hz (fast, then easing), the
    fall is a straight line in pitch (each moment a fixed fraction lower), and the turn at the top is rounded.
    """
    nr = int(n * rise)
    u = np.arange(nr) / nr
    up = lo + (hi - lo) * (1 - np.exp(-kr * u)) / (1 - np.exp(-kr))
    f = np.concatenate([up, hi * (lo / hi) ** (np.arange(n - nr) / (n - nr))])
    w = np.hanning(max(3, secs(smooth)))
    return np.convolve(np.tile(f, 3), w / w.sum(), mode="same")[n:2 * n]


def amp_tone(f):
    """The tone of an electronic siren before the horn: near square (odd harmonics), with a little saw for the even ones."""
    return d.square(f) * 0.7 + d.saw(f) * 0.3


def rotor(seconds, power, top_after=8.0, coast=7.5):
    """Speed (0..1) of a siren rotor over time. power(t) says whether the motor is on.

    Measured on a recording of a mechanical siren [M]: under power the pitch climbs almost in a straight line and reaches
    the top after about 8 s; coasting, it follows 1 / (1 + t / 7.5 s), fast at first and then very slowly (air drag).
    """
    step = 0.01
    k = -np.log(0.5) / top_after
    s, out = 0.0, []
    for i in range(int(seconds / step) + 2):
        s = min(1.0, s + step * k * (2.0 - s)) if power(i * step) else s - step * s * s / coast
        out.append(s)
    n = secs(seconds)
    return np.interp(np.arange(n) / SR, np.arange(len(out)) * step, out)


def chopper(f, rng, hiss=0.1):
    """A mechanical siren's tone: air cut by a spinning rotor. Harmonic levels as measured (2nd about -10 dB, 3rd -14 dB) [M]."""
    ph = np.cumsum(f) / SR
    y = sum(a * np.sin(2 * np.pi * (k * ph + rng.uniform())) for k, a in
            enumerate((1.0, 0.32, 0.2, 0.11, 0.07, 0.05, 0.035, 0.025, 0.018, 0.012), start=1))
    air = d.bp(d.noise(len(f), rng, "pink"), 300, 5000, 1) * (0.5 + 0.5 * np.sin(2 * np.pi * ph))   # the hiss is let out once per port
    return y + air * hiss * 3.0


def passby(x, rng, seconds, at, speed, closest, road=-17.0):
    """A sound source driving past: doppler, 1/distance level, left to right, a top end that opens as it nears, and its tyres."""
    n = secs(seconds)
    src = d.pad_to(d.mono(x), n + secs(1.0))[:n + secs(1.0)]
    tyres = d.bp(d.noise(len(src), rng, "pink"), 120, 1800, 1)
    tyres *= d.db(road) * np.sqrt(np.mean(src ** 2) / np.mean(tyres ** 2))
    y = d.doppler(src + tyres, speed=speed, distance=closest, at=at * seconds / (len(src) / SR))[:n]
    dist = np.sqrt(closest ** 2 + (speed * (np.arange(len(y)) / SR - at * seconds)) ** 2)
    return d.sweep(y, "lp", np.clip(8000.0 * (100.0 / dist) ** 0.56, 700.0, 14000.0), q=0.707, block=256)


def bell_ir(freqs, t60s, dbs, n, rng, beat=(0.4, 2.0), hardness=0.6):
    """One strike of a bell. Every partial is a close pair, because no bell is perfectly round: that makes the slow beating."""
    f2, t2, a2 = [], [], []
    for f, t, a in zip(freqs, t60s, dbs):
        b = rng.uniform(*beat)
        f2 += [f - b / 2, f + b / 2]
        t2 += [t, t * rng.uniform(0.8, 1.0)]
        a2 += [d.db(a) * 0.75, d.db(a) * rng.uniform(0.12, 0.35)]
    return d.modal(f2, t2, a2, n, rng, hardness)


def clack(n, rng, lo, hi, t60, thud=None):
    """The striker itself: a few milliseconds of band noise, and for a heavy clapper a low thud."""
    y = d.bp(d.noise(n, rng, "white"), lo, hi, 2) * d.perc(n, 0.0004, t60) * 3.0
    if thud:
        y = y + d.sine(d.glide(n, thud * 1.6, thud, 0.3)) * d.perc(n, 0.002, 0.12)
    return y


def strikes(ir, times, gains, n):
    """Hit a ringing object again and again: every hit starts the same ring on top of what is still sounding."""
    t = np.zeros(n)
    for at, g in zip(times, gains):
        if 0 <= secs(at) < n:
            t[secs(at) if at > 0 else 0] += g
    return signal.fftconvolve(t, ir)[:n]


def ring_out(x, seconds):
    """A long ring has to end somewhere: the last part is faded so the file is not cut while the bell still sounds."""
    return d.fade(x, 0.0, seconds)


def nes_pitch(f):
    """Snap a pitch to what the 2A03 pulse channel can play (an 11-bit timer), which is why its sweeps move in steps.
    sfx_chip snaps pitches inside its tracker; these presets draw their waves directly, so they keep their own."""
    return 1789773.0 / (16.0 * (np.round(1789773.0 / (16.0 * np.asarray(f, dtype=float)) - 1.0) + 1.0))


def frames(x, rate=60.0):
    """Hold a control curve for one video frame at a time, as a console's sound driver does."""
    idx = np.arange(len(x))
    k = int(SR / rate)
    return np.asarray(x)[idx - idx % k]


# ================================================================ siren
US_LO, US_HI = 700.0, 1600.0     # the Federal Signal PA300's range [S]


@preset("siren", "US police wail", "realistic", "signal", level=-22.0, heard="kept", loops=True,
        use="A police car on a call; slow wail, loops")
def siren_us_wail(rng):
    """The electronic wail: a near-square tone swept 700 to 1600 Hz, 5 s a cycle (the Federal Signal PA300's figures
    [S]). The shape of the sweep is fitted to the pitch track of a recorded patrol-car wail [M]: about 2 s up, easing
    into a rounded top, then about 3 s down in a straight line of pitch. Then a horn-loudspeaker chain (overdrive, a
    400 Hz to 3.5 kHz band, +6 dB at 1.2 kHz, a 1.5 ms mouth reflection [I]) and a short street echo. Two cycles,
    seamless, cut at the bottom of the sweep."""
    n = secs(5.0)
    f = whole_cycles(wail_curve(n, US_LO, US_HI))
    y = horn(amp_tone(np.tile(f, 4)))
    y = d.reverb(y, t60=0.7, mix=0.12, bright=0.4, seed=3)
    return d.finish(middle(y, n, 2), tail_db=None, fade_in=0, fade_out=0, dc=False)


@preset("siren", "US police yelp", "realistic", "signal", level=-22.0, heard="kept", loops=True,
        use="A police chase or urgent arrival; fast yelp, loops")
def siren_us_yelp(rng):
    """The same amplifier and horn chain as the wail, fitted to the pitch track of a recorded police yelp [M]: 590 to
    1455 Hz every 0.36 s, up in the first 28 % of the cycle and down, evenly in pitch, over the rest. About 4.3 s,
    seamless."""
    n = secs(0.36)
    f = whole_cycles(wail_curve(n, 590.0, 1455.0, rise=0.28, kr=2.0, smooth=0.02))
    y = horn(amp_tone(np.tile(f, 16)))
    y = d.reverb(y, t60=0.7, mix=0.12, bright=0.4, seed=3)
    return d.finish(middle(y, n, 12), tail_db=None, fade_in=0, fade_out=0, dc=False)


@preset("siren", "Ambulance hi-lo", "realistic", "signal", level=-22.0, heard="kept", loops=True,
        use="An ambulance on its way; two alternating notes, loops")
def siren_hilo(rng):
    """Two fixed notes, 615 Hz and 800 Hz, half a second each, with a 12 ms slide between them, all three measured on an
    ambulance recording (Commons 'AmbulanceSound1') [M]. A near-square tone through the horn chain, its band opened to
    4.2 kHz and its peak moved up to 1.9 kHz because the recording's third harmonics were strong [M], so it is nasal,
    not flute-like. 4 s, seamless."""
    n = secs(1.0)
    step = (np.arange(n) >= n // 2).astype(float)
    w = np.hanning(secs(0.012))
    g = np.convolve(np.tile(step, 3), w / w.sum(), mode="same")[n:2 * n]
    f = whole_cycles(615.0 * (800.0 / 615.0) ** g)
    y = d.lp(horn(amp_tone(np.tile(f, 6)), lo=380.0, hi=4200.0, peak=1900.0), 5000.0, 2)      # the reference's third harmonics (1.85 and 2.4 kHz) were strong
    y = d.reverb(y, t60=0.7, mix=0.12, bright=0.4, seed=3)
    return d.finish(middle(y, n, 4), tail_db=None, fade_in=0, fade_out=0, dc=False)


@preset("siren", "US police phaser", "realistic", "signal", level=-23.0, heard="kept", loops=True,
        use="Police forcing through a junction; rapid piercing chirps, loops")
def siren_us_phaser(rng):
    """A rapid train of falling chirps, 1600 down to 700 Hz twelve times a second, through the horn chain: the piercing
    tone police use to force a junction. The rate and the direction are remembered, not sourced [K]. 3 s, seamless."""
    n = secs(1.0 / 12.0)
    f = whole_cycles(d.glide(n, US_HI, US_LO, 0.8))
    y = horn(amp_tone(np.tile(f, 12 * 5)))
    y = d.reverb(y, t60=0.7, mix=0.12, bright=0.4, seed=3)
    return d.finish(middle(y, n * 12, 3), tail_db=None, fade_in=0, fade_out=0, dc=False)


def _martin(rng, cycles):
    """German two-tone air horn: a' and d'' (440 and 587 Hz, a fourth), each note from its own pair of horns."""
    note = secs(0.75)
    out = []
    for i in range(cycles * 2):
        f0 = 440.0 if i % 2 == 0 else 587.3
        scoop = 1.0 - 0.03 * np.exp(-np.arange(note) / SR / 0.02)          # a reed horn speaks slightly flat, then locks
        tone = sum(d.saw(f0 * det * scoop, phase=rng.uniform()) for det in (1.0, 1.006)) * 0.5
        breath = d.bp(d.noise(note, rng, "white"), f0 * 2, f0 * 8, 1) * 0.1
        env = d.fade(np.ones(note), 0.03, 0.05)
        out.append((tone + breath) * env)
    y = np.concatenate(out)
    y = d.saturate(d.lp(y, 4200, 2), 2.0)
    return reson(reson(d.hp(y, 300, 2), 1100.0, 2.5, 7.0), 2300.0, 3.0, 4.0)   # a brass bell's two formants, in place of a speaker band


@preset("siren", "European two-tone", "realistic", "signal", level=-22.0, heard="kept", loops=True,
        use="Emergency vehicle in a European street scene, loops")
def siren_eu_two_tone(rng):
    """The German emergency horn: 440 Hz and 587 Hz (the notes a' and d'', a perfect fourth [S]), 0.75 s each [I],
    starting on the low note. Built as air horns, not a loudspeaker: two slightly detuned saw 'reeds' per note, a 3 %
    flat scoop at each onset (a reed horn speaks slightly flat, then locks), breath noise and two brass formants [I].
    6 s, seamless."""
    y = _martin(rng, 6)
    n = secs(1.5)
    y = d.reverb(y, t60=0.8, mix=0.14, bright=0.4, seed=5)
    return d.finish(middle(y, n, 4), tail_db=None, fade_in=0, fade_out=0, dc=False)


@preset("siren", "Police car passing", "realistic", "foley", level=-20.0, heard="kept",
        use="A US police car speeds past the camera")
def siren_us_wail_passby(rng):
    """The US wail as a moving source: 65 km/h, passing 6 m away at 6.6 s into 12 s. Doppler by variable-speed playback
    (about 5 % up, then 5 % down), level as 1/distance, left to right, an air-absorption low-pass that opens as it
    nears, quiet tyre noise riding with it, and a street reverb. It starts about 119 m away. The `pass` mark, the sync
    point, is the moment it is level with the listener."""
    n = secs(5.0)
    f = wail_curve(n, US_LO, US_HI)
    y = passby(horn(amp_tone(np.tile(f, 3))), rng, seconds=12.0, at=0.55, speed=18.0, closest=6.0)
    y = d.reverb(y, t60=1.1, mix=0.16, bright=0.35, seed=7)[:secs(12.0)]
    return d.finish(d.fade(y, 0.3, 1.2), tail_db=None), {"pass": 6.6, "start": 0.0}


@preset("siren", "European siren passing", "realistic", "foley", level=-20.0, heard="kept",
        use="A European ambulance speeds past the camera")
def siren_eu_two_tone_passby(rng):
    """The European two-tone as a moving source: 72 km/h, passing 5 m away at 5 s into 10 s, with the same doppler,
    distance and street treatment as the US pass-by. After the pass both notes sit about a whole tone lower than
    before it. `pass` is the sync point."""
    y = passby(_martin(rng, 8), rng, seconds=10.0, at=0.5, speed=20.0, closest=5.0)
    y = d.reverb(y, t60=1.1, mix=0.16, bright=0.35, seed=7)[:secs(10.0)]
    return d.finish(d.fade(y, 0.3, 1.2), tail_db=None), {"pass": 5.0, "start": 0.0}


@preset("siren", "Distant city siren", "realistic", "bed", level=-27.0, heard="kept", loops=True,
        use="A far-off siren under a city night scene, loops")
def siren_distant_city(rng):
    """The US wail heard from about 1.5 km: the top cut at about 1.75 kHz for the air (about 8 kHz at 100 m and 1.5 kHz
    at 2 km [I]), two long building echoes (0.37 s and 0.83 s) and a 3 s wash at half the level of the direct sound, so
    the sweep smears. Two cycles, seamless, saved low for use as a bed under dialogue."""
    n = secs(5.0)
    f = whole_cycles(wail_curve(n, US_LO, US_HI))
    y = d.lp(horn(amp_tone(np.tile(f, 5))), air_cutoff(1500.0), 2)
    y = y + 0.5 * comb(comb(y, 0.37, -5.0), 0.83, -8.0)
    y = d.reverb(y, t60=3.0, mix=0.5, bright=0.2, pre_delay=0.06, seed=11)
    return d.finish(middle(y, n, 2), tail_db=None, fade_in=0, fade_out=0, dc=False)


@preset("siren", "Air-raid siren", "realistic", "signal", level=-20.0, heard="kept",
        use="War or disaster warning; one siren winds up and down")
def siren_airraid_single(rng):
    """A single-tone mechanical siren fitted to a recorded rooftop siren (Commons 'Folha de S. Paulo 6pm Siren') [M]:
    under power the pitch climbs almost in a straight line to 451 Hz in 8 s and holds; when the motor stops at 15 s it
    coasts down as 451 / (1 + t / 7.5 s), much longer than the wind-up and never quite stopping. The level follows rotor
    speed to the power 2.3; harmonics at the measured levels, with air hiss let out once per port; a slow uneven swell
    of several dB from the turning horn; a long outdoor echo. 451 Hz is also inside the 430 to 460 Hz given for the
    Chrysler siren [S]. Marks: start, `full` (top speed) and `motor_off`."""
    T = 28.0
    s = rotor(T, lambda t: t < 15.0)
    n = len(s)
    swell = d.db(4.5 * np.clip(drift(n, rng, 1.0), -2.0, 2.0))                # the reference swells by several dB over a second or two
    y = chopper(451.0 * s, rng) * s ** 2.3 * swell
    y = d.lp(d.hp(y, 120, 2), 5200, 2)
    y = y + 0.4 * comb(y, 0.29, -3.0)
    y = d.reverb(y, t60=2.2, mix=0.25, bright=0.3, pre_delay=0.04, seed=13)[:n]
    return d.finish(d.fade(y, 0.2, 3.0), tail_db=None), {"start": 0.0, "full": 8.0, "motor_off": 15.0}


@preset("siren", "Air-raid sirens over a city", "cinematic", "signal", level=-21.0, heard="kept",
        use="An attack warning across a whole city; several sirens, eerie")
def siren_airraid_city(rng):
    """The wavering 'attack' signal on dual-tone sirens (two rotors with 5 and 6 ports, a minor third: 440 and 528 Hz at
    full speed): the motor is switched on and off so the pitch climbs and sags three times, then coasts out. Three
    sirens at 0.6, 1.3 and 2.4 km, each started a little later and running a little off speed, so they drift against
    each other, with the air's low-pass for each distance, the delay of sound travel and a 4 s wash. 34 s."""
    T = 34.0
    n = secs(T)
    power = lambda t: t < 6.0 or 10.5 <= t < 14.5 or 19.0 <= t < 22.5         # noqa: E731
    out = np.zeros((n, 2))
    for metres, late, tune, pos in ((600.0, 0.0, 1.0, -0.25), (1300.0, 1.1, 0.972, 0.5), (2400.0, 2.3, 1.021, -0.6)):
        s = rotor(T, lambda t, late=late: power(t - late) and t >= late)
        y = (chopper(440.0 * tune * s, rng) + 0.8 * chopper(528.0 * tune * s, rng)) * s ** 2.3
        y = d.lp(d.hp(y, 120, 2), air_cutoff(metres), 2) * (600.0 / metres) ** 0.7
        k = secs((metres - 600.0) / 343.0)                                  # sound-travel time, counted from the nearest siren
        y = np.concatenate([np.zeros(k), y])[:n]
        out += d.pan(y, pos)
    out = d.reverb(out, t60=4.0, mix=0.4, bright=0.2, pre_delay=0.08, seed=17)[:n]
    return d.finish(d.fade(out, 0.3, 4.0), tail_db=None)


@preset("siren", "8-bit police siren", "8-bit", "signal", level=-23.0, heard="kept", loops=True,
        use="The cops show up in a retro game, loops")
def siren_8bit(rng):
    """One 50 % pulse channel, its pitch swept from 600 to 1500 Hz and back, linear in Hz, in 0.8 s, updated once per
    video frame and snapped to the pitches an NES timer can make, so the steps are heard on purpose. No filter, no room.
    Two cycles, seamless."""
    n = int(SR / 60.0) * 48                                                    # 48 frames = 0.8 s
    tri = 1.0 - np.abs(np.linspace(-1.0, 1.0, n, endpoint=False))
    f = whole_cycles(nes_pitch(frames(600.0 + 900.0 * tri)))
    return d.finish(d.square(np.tile(f, 2)) * 0.8, tail_db=None, fade_in=0, fade_out=0, dc=False)


@preset("siren", "Police whoop-whoop", "youtube", "accent", level=-21.0, heard="kept",
        use="Busted! Someone gets caught, in an edit")
def siren_youtube_whoop(rng):
    """Two short manual-siren bursts for an edit, the 'pull over' whoop of a US patrol car: each rises from 600 to
    1500 Hz in 0.3 s and is cut, the two 0.42 s apart so they do not blur into one sweep, through the horn chain, dry.
    Rise time and spacing are guesses [I]. Marks whoop1 and whoop2."""
    m = secs(0.34)
    one = horn(amp_tone(d.glide(m, 600.0, 1500.0, 0.8))) * d.fade(np.ones(m), 0.01, 0.03)
    y = d.layer([(one, 0.0, 0), (one, 0.42, 0)])
    return d.finish(d.reverb(y, t60=0.3, mix=0.05, bright=0.4, seed=23), tail_db=-50.0), {"whoop1": 0.0, "whoop2": 0.42}


# ================================================================ bell
# Partials of an 80 cm church bell cast in 1498, measured on a recording (Commons 'Kirchenglocke Wernrode') [M]: (Hz, dB
# in the first 100 ms, 60 dB decay in s). The nominal leads the strike and is gone in under two seconds; the hum and
# prime carry the long ring.
CHURCH = [(252.7, -4.2, 24.0), (443.8, 0.0, 18.0), (590.3, -0.7, 5.2), (730.0, -8.7, 3.5), (992.4, 6.0, 1.7), (1183.6, -6.5, 0.8),
          (1246.6, -2.0, 1.1), (1265.6, -6.7, 0.8), (1482.4, -7.1, 2.6), (1845.7, -8.3, 1.8), (2032.5, -5.8, 4.3), (2647.7, -4.0, 1.4),
          (3295.9, -14.0, 2.0)]
# The same bell re-tuned the modern way: hum, prime, tierce, quint, nominal at 0.5, 1, 1.2, 1.5, 2 of the prime [S].
MODERN = [(0.5, -4.2, 24.0), (1.0, 0.0, 18.0), (1.2, -0.7, 5.2), (1.5, -8.7, 3.5), (2.0, 6.0, 1.7), (2.5, -2.0, 1.1), (2.667, -6.5, 0.8),
          (3.0, -7.1, 2.6), (4.0, -5.8, 3.0), (5.333, -8.6, 1.4), (6.667, -14.0, 2.0)]


def _church_ir(rng, n, scale=1.0, t_scale=1.0, hardness=0.5):
    """The measured bell, optionally scaled in size, plus the short metallic splash of many high partials at the strike."""
    y = bell_ir([f * scale for f, _, _ in CHURCH], [t * t_scale for _, _, t in CHURCH], [a for _, a, _ in CHURCH], n, rng, hardness=hardness)
    hi_f = rng.uniform(3600.0, 9000.0, 14) * scale
    y += bell_ir(hi_f, rng.uniform(0.3, 1.1, 14) * t_scale, rng.uniform(-30.0, -20.0, 14), n, rng, beat=(2.0, 9.0), hardness=hardness)
    return y + clack(n, rng, 500 * scale, 5000 * scale, 0.05, thud=110.0 * scale) * d.db(-14.0)


@preset("bell", "Church bell, one toll", "realistic", "signal", level=-20.0, heard="kept",
        use="A village church bell strikes once")
def bell_church_single(rng):
    """One strike of a bell whose main partials (hum 253 Hz, prime 444, tierce 590, nominal 992 ...) and their decay
    times (the hum about 24 s, the nominal under 2 s) were measured on a recording of an 80 cm bell from 1498 [M]. Each
    partial is a slightly split pair, so it beats; a clapper thud and a splash of short high partials make the strike;
    heard from outside. An old-style bell with a flat prime, so a little sour, like a village church. The real one rings
    on; this one is faded out over the last 4 s of 13."""
    n = secs(13.0)
    y = _church_ir(rng, n)
    y = d.reverb(d.lp(y, 9000, 1), t60=2.0, mix=0.16, bright=0.4, pre_delay=0.03, seed=29)[:n]
    return d.finish(ring_out(y, 4.0), tail_db=None)


@preset("bell", "Church bell, slow toll", "realistic", "signal", level=-20.0, heard="kept",
        use="A funeral, or a clock striking the hour")
def bell_church_toll(rng):
    """A larger bell tolled four times, 3.6 s apart, each strike landing on the ring of the last. The partials follow
    the measured 1498 bell [M] moved onto modern true-harmonic tuning on a 330 Hz prime [S], with decays 1.3 times
    longer for the bigger bell, heard from about 300 m with a town echo. The strikes vary a little in strength. Marks
    toll1 to toll4; 22 s."""
    n = secs(22.0)
    prime = 330.0
    ir = bell_ir([prime * r for r, _, _ in MODERN], [t * 1.3 for _, _, t in MODERN], [a for _, a, _ in MODERN], secs(18.0), rng, hardness=0.45)
    ir += bell_ir(rng.uniform(2400.0, 6500.0, 14), rng.uniform(0.4, 1.4, 14), rng.uniform(-30.0, -20.0, 14), len(ir), rng, beat=(2.0, 9.0))
    ir += clack(len(ir), rng, 300, 3500, 0.06, thud=75.0) * d.db(-14.0)
    times = [0.0, 3.6, 7.2, 10.8]
    y = strikes(ir, times, [1.0, 0.86, 0.95, 0.8], n)
    y = d.lp(y, air_cutoff(300.0), 1)
    y = y + 0.25 * comb(y, 0.41, 0.0)
    y = d.reverb(y, t60=2.8, mix=0.25, bright=0.3, pre_delay=0.05, seed=31)[:n]
    return d.finish(ring_out(y, 5.0), tail_db=None), {f"toll{i + 1}": t for i, t in enumerate(times)}


@preset("bell", "Great bell of doom", "cinematic", "accent", level=-18.0, heard="kept",
        use="An ominous title card or a death; huge and slow")
def bell_church_doom(rng):
    """The measured church-bell partials scaled down to 0.3 of their pitch (hum 76 Hz, prime 133 Hz, nominal 298 Hz),
    decays 1.8 times longer, a soft heavy clapper and a sine sub under the strike, in a 6 s hall. One toll for a title
    card or a death. It needs speakers with bass: on a phone only the upper partials remain. 16 s."""
    n = secs(16.0)
    y = _church_ir(rng, n, scale=0.3, t_scale=1.8, hardness=0.25)
    y = y + d.sine(d.glide(n, 70.0, 48.0, 0.2)) * d.perc(n, 0.004, 1.8) * 0.5
    y = d.reverb(y, t60=6.0, mix=0.35, bright=0.3, pre_delay=0.05, seed=37)[:n]
    return d.finish(ring_out(y, 5.0), tail_db=None)


# A brass hand bell (Internet Archive, 'Old fashioned school bell') [M]: (Hz, dB at the strike, 60 dB decay in s). Three
# strong partials; the upper two lead the strike and fade first. Levels set so that one stroke measures like one stroke
# of the recording.
HAND = [(751.5, 0.0, 8.0), (1452.8, 3.0, 3.3), (2514.4, 7.0, 1.5), (3861.7, -19.0, 0.65), (4230.8, -19.0, 0.9), (5439.0, -20.0, 0.65)]


@preset("bell", "Hand bell, swung", "realistic", "signal", level=-20.0, heard="kept",
        use="A town crier, a school yard or a dinner call")
def bell_hand_swung(rng):
    """Fitted to a recorded old school hand bell [M]: partials at 752, 1453 and 2514 Hz, the upper two loudest at the
    strike, ringing about 8, 3 and 1.5 s, with three weak ones above. Swung slowly, one stroke every 1.1 to 1.3 s as in
    the recording, and on each stroke the clapper chatters: six to ten rebounds 9 to 20 ms apart, the first the hardest,
    so each stroke is a 'clang' rather than a clean 'ding'. Four strokes, then it rings out. Marks stroke1 to
    stroke4."""
    n = secs(8.0)
    m = secs(7.0)
    irs = [bell_ir([f for f, _, _ in HAND], [t for _, _, t in HAND], [a for _, a, _ in HAND], m, rng, beat=(1.0, 5.0), hardness=0.85)
           + clack(m, rng, 2500, 9000, 0.012) * d.db(-18.0) for _ in range(2)]
    marks, times, gains, t = {}, [[], []], [[], []], 0.0
    for stroke in range(4):
        marks[f"stroke{stroke + 1}"] = t
        at, g = t, rng.uniform(0.8, 1.0)
        for hit in range(int(rng.integers(6, 11))):
            times[stroke % 2].append(at)                                      # the clapper lands on the other side on the way back
            gains[stroke % 2].append(g)
            at += rng.uniform(0.009, 0.02)
            g = rng.uniform(0.08, 0.2) * 0.9 ** hit                       # rebounds are light: heavy ones cancel partials at random
        t += rng.uniform(1.1, 1.3)
    y = sum(strikes(irs[k], times[k], gains[k], n) for k in range(2))
    y = d.reverb(y, t60=0.6, mix=0.1, bright=0.6, seed=41)[:n]
    return d.finish(ring_out(y, 2.5), tail_db=None), marks


# A thumb-flick bicycle bell (Commons 'Bicycle-bell-1') [M]: four partials, each a pair about 1% apart, ringing a little
# over a second.
BIKE_F = [1712.4, 4401.9, 7879.4, 11944.0]
BIKE_DB = [0.0, -2.5, -15.7, 6.0]       # the top partial is entered above its measured average: it dies in 0.4 s, so an average hides it
BIKE_T60 = [1.2, 1.5, 1.2, 0.4]


def _bike_ir(rng, n, scale=1.0, t_scale=1.0, darker=0.0):
    y = np.zeros(n)
    for i, (f, a, t) in enumerate(zip(BIKE_F, BIKE_DB, BIKE_T60)):
        a = a - darker * i
        split = f * rng.uniform(0.004, 0.011)                                  # the reference pairs are 18 to 20 Hz apart: a fast shimmer
        y += d.modal([f * scale, (f - split) * scale], [t * t_scale, t * t_scale], [d.db(a), d.db(a - rng.uniform(8.0, 18.0))], n, rng, hardness=1.0)
    return y + clack(n, rng, 2500, 12000, 0.008) * d.db(-10.0)


@preset("bell", "Bike bell, ding-ding", "realistic", "signal", level=-21.0, heard="kept",
        use="A cyclist warns someone to move; two quick dings")
def bell_bike_ding_ding(rng):
    """Fitted to a recorded thumb-flick bike bell [M]: partials at 1712, 4402, 7879 and 11944 Hz at the measured levels,
    each a pair about 1 % apart (the fast shimmer), ringing 1.2 to 1.5 s; two strikes 240 ms apart, the second a little
    harder and ringing into the first, each with the striker's tick. Dry and close. Marks ding1 and ding2."""
    n = secs(1.9)
    y = strikes(_bike_ir(rng, secs(1.7)), [0.0, 0.24], [0.85, 1.0], n)
    y = d.reverb(y, t60=0.3, mix=0.05, bright=0.7, seed=47)
    return d.finish(y, tail_db=-55.0), {"ding1": 0.0, "ding2": 0.24}


# A child's rotary bicycle bell (Commons 'Rotating-bicycle-bell') [M]: the strikers hit in the same uneven pattern on
# every turn of the gear: (ms into the turn, dB). One turn of that small bell took 445 ms.
ROTARY_HITS = [(0, 0), (9, -13), (90, -2), (98, -21), (160, -9), (245, 0), (258, -15), (306, -3)]


@preset("bell", "Bike bell, brrring", "realistic", "signal", level=-21.0, heard="kept",
        use="A cyclist rings a long 'brrring' to clear the way")
def bell_bike_rotary(rng):
    """The dome of the ding-ding bike bell struck by a rotary striker: the uneven eight-hit pattern measured on a
    child's rotary bell [M], with the gear turning 1.7 times faster, so about 30 hits a second (25 to 40 [I]), for
    0.85 s; then the dome rings out. Dry, because a bike bell is outdoors. `off` is where the thumb lets go."""
    n = secs(2.3)
    ir = _bike_ir(rng, secs(1.7))
    turn = 0.445 / 1.7
    times, g = [], []
    for k in range(4):
        for ms, a in ROTARY_HITS:
            t = (k + ms / 445.0) * turn + rng.uniform(-0.0015, 0.0015)
            if t < 0.85:
                times.append(max(t, 0.0))
                g.append(d.db(a + rng.uniform(-2.0, 2.0)))
    return d.finish(strikes(ir, times, g, n), tail_db=-55.0), {"start": 0.0, "off": 0.85}


# A ringside gong bell (Commons 'Dingdingding') [M]; the two partials near 1.3 and 2.3 kHz ring longest.
RING_F = [492.2, 1286.1, 2251.8, 3324.8, 4520.9, 5825.3, 7259.8]
RING_DB = [-18.0, -1.4, 0.0, -5.0, -1.0, -8.0, -18.0]
RING_T60 = [2.5, 4.5, 4.5, 1.7, 1.8, 0.6, 1.0]


@preset("bell", "Boxing ring bell", "realistic", "signal", level=-20.0, heard="kept",
        use="A round starts or a fight ends")
def bell_boxing(rng):
    """Fitted to a recorded ringside bell [M]: seven partials from 492 Hz to 7.3 kHz, the two near 1.3 and 2.3 kHz
    ringing longest, struck three times 240 ms apart by a hard hammer with its knock, in a hall. Harsh and clangy, not
    pretty. Marks ding1 to ding3."""
    n = secs(4.0)
    ir = bell_ir(RING_F, RING_T60, RING_DB, secs(3.5), rng, beat=(1.5, 7.0), hardness=0.9) + clack(secs(3.5), rng, 700, 6000, 0.02, thud=160.0) * d.db(-10.0)
    times = [0.0, 0.24, 0.48]
    y = strikes(ir, times, [0.9, 1.0, 0.95], n)
    y = d.reverb(y, t60=1.3, mix=0.14, bright=0.5, seed=59)[:n]
    return d.finish(ring_out(y, 1.2), tail_db=None), {f"ding{i + 1}": t for i, t in enumerate(times)}


# A counter bell (Internet Archive, 'Front desk bells') [M]: (Hz, dB, 60 dB decay in s). The second partial is the loud
# one; the lowest is a pair 30 Hz apart that rings longest. A second recording ('Service bell') had the same shape an
# octave higher.
DESK = [(1327.1, -16.5, 9.0), (1357.2, -16.2, 5.6), (3673.8, 0.0, 2.7), (6847.8, 0.0, 1.0), (10623.8, -12.0, 0.45)]


@preset("bell", "Reception desk bell", "realistic", "signal", level=-21.0, heard="kept",
        use="Service, please: a hotel counter or a shop")
def bell_desk(rng):
    """Fitted to a recorded front-desk bell [M]: the plunger's click, then, 12 ms later, a dome whose loud partial is at
    3.67 kHz (ringing 2.7 s), over a quieter pair at 1327 and 1357 Hz that beats 30 times a second and rings longest,
    with a partial at 6.8 kHz as loud as the main one for the first instant and one at 10.6 kHz, both short. One tap: a
    bright ding with a low purr under it. The `ding` mark is where the dome sounds."""
    n = secs(4.0)
    y = d.modal([f for f, _, _ in DESK], [t for _, _, t in DESK], [d.db(a) for _, a, _ in DESK], n, rng, hardness=1.0)
    y = np.concatenate([np.zeros(secs(0.012)), y])[:n] + clack(n, rng, 800, 5000, 0.01, thud=220.0) * d.db(-16.0)   # the button bottoms out, then the dome sounds
    y = d.reverb(y, t60=0.5, mix=0.08, bright=0.6, seed=61)[:n]
    return d.finish(ring_out(y, 1.5), tail_db=None), {"ding": 0.012}


# An electric school bell (Internet Archive, 'Class bell') [M]: (Hz, dB, 60 dB decay in s). Almost all of it is above
# 3 kHz.
SCHOOL = [(1323.0, -20.0, 0.9), (2320.0, -16.0, 0.9), (3475.3, -1.3, 1.0), (4764.4, 0.0, 0.9), (6191.2, -1.7, 0.6), (7780.2, -0.9, 0.7),
          (9495.5, -0.7, 0.9), (11339.7, -7.0, 0.8)]


@preset("bell", "Electric school bell", "realistic", "signal", level=-21.0, heard="kept",
        use="Class is over, or a factory shift bell")
def bell_school(rng):
    """Fitted to a recorded electric class bell [M]: a gong whose partials run from 3.5 to 11 kHz at nearly equal
    strength (99 % of the recording's energy was above 3 kHz), hammered unevenly every 8 to 26 ms (about 60 hits a
    second) for 2.5 s; when the hammer stops it drops 15 dB in the first half second and rings out. A quiet hammer clack
    rides on every hit. Marks: start, and `off` where the hammer stops."""
    n = secs(4.2)
    m = secs(1.6)
    ir = bell_ir([f for f, _, _ in SCHOOL], [t for _, _, t in SCHOOL], [a for _, a, _ in SCHOOL], m, rng, beat=(3.0, 12.0), hardness=1.0)
    times, t = [], 0.0
    while t < 2.5:
        times.append(t)
        t += rng.uniform(0.008, 0.026)
    g = rng.uniform(0.5, 1.0, len(times))
    y = strikes(ir, times, g, n) + strikes(clack(secs(0.02), rng, 1500, 8000, 0.008), times, g, n) * d.db(-16.0)
    y = d.reverb(y, t60=0.9, mix=0.12, bright=0.6, seed=67)
    return d.finish(y, tail_db=-55.0), {"start": 0.0, "off": 2.5}


@preset("bell", "8-bit ding-dong", "8-bit", "signal", level=-23.0, heard="kept",
        use="A doorbell or shop bell in a retro game")
def bell_8bit(rng):
    """Two notes on one 12.5 % pulse channel, E6 then C6 0.4 s later, each snapped to an NES timer pitch, with a 16-step
    volume decay updated once per video frame. No room. A doorbell or a shop bell in an NES game. Marks ding and
    dong."""
    def note(f, length):
        m = secs(length)
        vol = np.floor(15.0 * np.exp(-np.arange(m) / SR / (length * 0.3))) / 15.0
        return (d.square(nes_pitch(f), m, width=0.125) + 0.75) * frames(vol)   # centred first: a lopsided pulse thumps at every volume step
    y = d.mono(d.layer([(note(1318.5, 0.45), 0.0, 0), (note(1046.5, 0.7), 0.4, 0)]))
    return d.finish(y), {"ding": 0.0, "dong": 0.4}


# ================================================================ fireworks
def clicks(n, rng, rate0, tau, sparse=0.0, lo=700.0, hi=4000.0, spread=0.8, floor_db=-30.0, top=5000.0):
    """Firework crackle: separate tiny bangs. Their rate starts at rate0 per second and dies away with time constant tau
    (plus `sparse` per second that never stops); a few are loud and most are small. Returns stereo."""
    out = np.zeros((n, 2))
    T = n / SR
    cand_t = np.sort(rng.uniform(0.0, T, rng.poisson((rate0 + sparse) * T)))
    keep = rng.random(len(cand_t)) < (rate0 * np.exp(-cand_t / tau) + sparse) / (rate0 + sparse)
    for at in cand_t[keep]:
        m = secs(rng.uniform(0.0008, 0.004))
        tt = np.arange(m) / SR
        fc = lo * (hi / lo) ** rng.random()
        c = np.sin(2 * np.pi * fc * tt + rng.uniform(0, 6.28)) * np.exp(-tt / rng.uniform(0.00015, 0.0006))
        c = (c + 0.5 * rng.standard_normal(m) * np.exp(-tt / 0.0003)) * d.db(rng.uniform(floor_db, 0.0))
        i = int(at * SR)
        m = min(m, n - i)
        th = (rng.uniform(-spread, spread) + 1.0) * np.pi / 4.0
        out[i:i + m, 0] += c[:m] * np.cos(th)
        out[i:i + m, 1] += c[:m] * np.sin(th)
    # a snap has no bass (unfiltered, each one thumps); the recorded crackle sat at 640 Hz to 2.5 kHz and was 10 dB down at 5 kHz
    return d.lp(d.hp(out, 400.0, 2), top, 1)


def burst(n, rng, size=1.0, crack=1.0, roll=2.0):
    """An aerial shell bursting, fitted to two bursts in a crowd recording of a display [M].

    Measured there: the bang is over very fast (10 dB down in 10 to 30 ms, 20 dB down in 20 to 50 ms), it is strongest at
    80 to 160 Hz and loses about 6 dB per octave above 640 Hz, and what follows is a rumble 20 to 30 dB below the bang.
    size > 1 is a bigger shell (lower, longer).
    """
    t = np.arange(n) / SR
    crk = d.hp(d.lp(d.noise(n, rng, "pink"), 1100.0 / size ** 0.5, 1), 60.0, 2) * d.perc(n, 0.0005, 0.085 * size)
    thump = d.sine(d.glide(n, 150.0 / size, 75.0 / size, 0.15)) * d.perc(n, 0.001, 0.13 * size)
    mid = d.bp(d.noise(n, rng, "pink"), 250.0, 2500.0, 1) * d.perc(n, 0.01, 0.6 * size)
    rumble = d.bp(d.noise(n, rng, "brown"), 50.0, 450.0, 1) * d.perc(n, 0.03, roll) * (1.0 + 0.45 * np.clip(drift(n, rng, 5.0), -2.0, 2.0))
    return crk * crack * 4.0 + thump * 0.9 + (mid * 0.25 + rumble * 0.3) * np.clip(t / 0.03, 0, 1)


def lift(n, rng):
    """The mortar's lift charge: a short low pop (sine falling 120 to 45 Hz in 80 ms plus a 5 ms click, under 300 Hz)."""
    return d.lp(d.sine(d.glide(n, 120.0, 45.0, 0.4)) * d.perc(n, 0.001, 0.14) + d.noise(n, rng, "white") * d.perc(n, 0.0003, 0.012) * 2.0, 300.0, 2)


def nes_noise(n, rng, rate):
    """The console noise channel: random bits clocked at `rate` per second (a number or a per-sample curve)."""
    ph = np.cumsum(np.broadcast_to(np.asarray(rate, dtype=float), (n,))) / SR
    bits = rng.choice([-1.0, 1.0], int(ph[-1]) + 2)
    return bits[ph.astype(int)]


def far(x, metres):
    """Put a whole sound at one distance in the open: level as 1/distance (from 100 m) and the top taken off by the air
    (air_cutoff, two poles). All layers of one sound go through it together, so no part is nearer or crisper than the rest;
    and nothing gets an echo, because outdoors there is no wall to send one back."""
    return d.lp(x, air_cutoff(metres), 2) * (100.0 / metres)


def far_crackle(n, rng, rate0, tau, **k):
    """Crackle as a crowd hears it. In a display recording the snaps sat between 640 Hz and 2.5 kHz, lower than the close
    crackle (700 Hz-4 kHz), so here they are centred lower and their top is cut at 2.5 kHz; far() still adds the distance."""
    return clicks(n, rng, rate0, tau, lo=450.0, hi=2200.0, top=2500.0, **k)


def low_roll(n, rng, t60):
    """The one tail an outdoor bang keeps: a dull rumble under 250 Hz rolling back off the land, different in each ear."""
    return np.stack([d.bp(d.noise(n, rng, "brown"), 40.0, 250.0, 1) for _ in range(2)], axis=1) * d.perc(n, 0.06, t60)[:, None]


@preset("fireworks", "One shell, from the crowd", "realistic", "foley", level=-18.0, heard="kept",
        use="One firework launches and bursts, watched from a distance")
def fireworks_shell_real(rng):
    """A 4-inch shell heard from the crowd, all of it about 300 m away: the mortar's thump, a faint hiss as it climbs, a
    silent beat, then the burst 3.3 s after the thump (a very short crack, a low thump and a rumble 20 to 30 dB under
    the bang, fitted to two bursts in a crowd recording of a display [M]), a dull roll under 250 Hz after it (its 80 and
    160 Hz bands within about 3 dB of that recording's for 2 s [M]), and crackle from 0.35 s after the burst: a decaying
    random train of snaps (120 a second, a 0.8 s time constant) pitched where the recording's crackle sat, 640 Hz to
    2.5 kHz [M]. The whole mix goes through one distance filter (1/distance, the air's top cut at 300 m), with no echo
    and no reverb, so no layer is nearer than the rest. The flight time and the climb hiss have no reference [I].
    `burst` is the bang and the sync point; `launch` is the thump."""
    T = 3.3
    m = secs(1.6)
    hiss = d.sweep(d.noise(m, rng, "white"), "bp", d.glide(m, 900.0, 2600.0, 0.7), q=1.2, block=128) * d.bell_curve(m, 0.12, 0.2, skew=2.0)
    b = burst(secs(5.0), rng, size=1.0, crack=1.0, roll=2.5)
    k = secs(3.5)
    cr = d.fade(far_crackle(k, rng, 120.0, 0.8, sparse=3.0, spread=0.3) * np.clip(1.2 - np.arange(k) / SR / 3.5, 0, 1)[:, None], 0.0, 1.0)
    y = d.layer([(lift(secs(0.4), rng), 0.0, -9), (d.pan(hiss, np.linspace(-0.1, 0.1, m)), 0.12, -30), (b, T, 0),
                 (low_roll(secs(5.0), rng, 5.0), T, -6), (cr, T + 0.35, -8)])
    return d.finish(far(y, 300.0), tail_db=-60.0), {"burst": T, "launch": 0.0}


@preset("fireworks", "Whistling rocket and burst", "cinematic", "accent", level=-18.0, heard="kept",
        use="A big celebration moment; a rocket screams up and bursts")
def fireworks_whistle_burst(rng):
    """A screaming rocket for 1.5 s: a triangle whistle with two harmonics, breath noise and an 8 Hz, 2 % wobble,
    falling from 3.5 to 2.3 kHz (a whistle falls as its burning front recedes [S]; the Hz are a guess [I]), over the
    broad rush of its motor (shaped like a recorded bottle rocket: even from 1.3 to 5 kHz, 10 dB down at 320 Hz, falling
    about 30 dB in its first second [M]; here 8 dB under the whistle at the start), fading as it climbs; 0.35 s of
    nothing; then a large burst with a dense crackle shower spread wide and a long low roll off the land, different in
    each ear. Every layer is at one distance, about 100 m (1/distance, the air's top cut), with no reverb. `burst` is
    the bang."""
    m = secs(1.5)
    t = np.arange(m) / SR
    f = d.glide(m, 3500.0, 2300.0, 0.8) * (1.0 + 0.02 * np.sin(2 * np.pi * 8.0 * t))
    wh = d.triangle(f) + 0.3 * d.sine(f * 2.0) + 0.15 * d.sine(f * 3.0) + d.sweep(d.noise(m, rng, "white"), "bp", f, q=4.0, block=128) * 1.2
    rush = d.lp(d.hp(d.noise(m, rng, "pink"), 700.0, 2), 9000.0, 1) * d.perc(m, 0.02, 1.4) * 3.8      # 8 dB under the whistle at first
    wh = (wh + rush) * np.clip(t / 0.04, 0, 1) * (1.0 - 0.75 * t / 1.5) * np.clip((1.5 - t) / 0.12, 0, 1)
    T = 1.85
    b = burst(secs(6.0), rng, size=1.5, crack=1.2, roll=4.0)
    k = secs(4.5)
    cr = d.fade(far_crackle(k, rng, 220.0, 1.1, sparse=4.0, spread=0.8) * np.clip(1.3 - np.arange(k) / SR / 4.5, 0, 1)[:, None], 0.0, 1.0)
    y = d.layer([(d.pan(wh, np.linspace(-0.5, 0.1, m)), 0.0, -14), (b, T, 0), (low_roll(secs(6.0), rng, 6.0), T, -6), (cr, T + 0.3, -12)])
    return d.finish(d.fade(far(y, 100.0), 0.0, 1.5), tail_db=None), {"burst": T, "start": 0.0}


@preset("fireworks", "8-bit rocket and pop", "8-bit", "accent", level=-22.0, heard="kept",
        use="A level cleared or a win in a retro game")
def fireworks_8bit(rng):
    """A 25 % pulse rising from 300 to 2000 Hz in 0.8 s in frame steps and timer pitches, two frames of silence, then
    the noise channel for the burst (its clock falling from 9 kHz to 400 Hz while the volume steps down) and a second of
    sparse two-frame noise blips at random spacings for the sparkle. No room. `burst` is the pop."""
    k = int(SR / 60.0)
    m = k * 48
    rise = (d.square(nes_pitch(frames(d.glide(m, 300.0, 2000.0, 1.0))), width=0.25) + 0.5) * frames(np.floor(np.linspace(6.0, 13.0, m)) / 15.0)
    T = (m + 2 * k) / SR
    bm = k * 36
    boom = nes_noise(bm, rng, frames(d.glide(bm, 9000.0, 400.0, 0.5))) * frames(np.floor(15.0 * np.exp(-np.arange(bm) / SR / 0.2)) / 15.0)
    parts = [(rise * 0.7, 0.0, 0), (boom, T, 0)]
    at = T + 0.25
    while at < T + 1.3:
        parts.append((nes_noise(2 * k, rng, rng.choice([14000.0, 7000.0, 28000.0])) * rng.choice([4.0, 6.0, 9.0]) / 15.0, round(at * 60.0) / 60.0, 0))
        at += rng.choice([3, 4, 5, 6, 8, 10]) / 60.0
    return d.finish(d.mono(d.layer(parts))), {"burst": T, "start": 0.0}


@preset("fireworks", "Cartoon rocket and twinkle", "cartoon", "accent", level=-21.0, heard="kept",
        use="A cute 'yay' moment in a kids' video")
def fireworks_cartoon(rng):
    """A slide-whistle rise (a sine with breath, 500 Hz to 2.6 kHz in 0.9 s, speeding up), a tiny gap, a soft round
    pitched pop (a 420 Hz blip falling about an octave, with a click), then sixteen little bell tings between 2.5 and
    6.5 kHz scattered over 1.2 s, thinning out. Made up for the world; nothing here is measured. `pop` is the sync
    point."""
    m = secs(0.9)
    t = np.arange(m) / SR
    f = d.glide(m, 500.0, 2600.0, 1.7) * (1.0 + 0.01 * np.sin(2 * np.pi * 6.0 * t))
    wh = (d.sine(f) * 0.8 + d.sine(f * 2.0) * 0.1 + d.sweep(d.noise(m, rng, "white"), "bp", f, q=6.0, block=128) * 0.5) * d.fade(np.ones(m), 0.03, 0.02)
    T = 0.96
    p = secs(0.2)
    pop = d.sine(d.glide(p, 420.0, 200.0, 0.4)) * d.perc(p, 0.001, 0.12) + d.hp(d.noise(p, rng, "white"), 2000) * d.perc(p, 0.0003, 0.015) * 0.8
    parts = [(wh, 0.0, -4), (pop, T, 0)]
    for at in np.sort(rng.uniform(0.0, 1.0, 16) ** 1.6 * 1.2):
        f0 = rng.uniform(2500.0, 6500.0)
        ting = d.modal([f0, f0 * 2.57, f0 * 4.6], [0.35, 0.2, 0.1], [1.0, 0.4, 0.15], secs(0.4), rng, hardness=0.9)
        parts.append((d.pan(ting, rng.uniform(-0.7, 0.7)), T + 0.08 + at, rng.uniform(-18.0, -8.0)))
    return d.finish(d.reverb(d.layer(parts), t60=0.5, mix=0.12, bright=0.7, seed=79), tail_db=-50.0), {"pop": T, "start": 0.0}


def _shell_far(rng, metres, size, crackle):
    """One shell of a far display, as it arrives: its burst and, for some, a faint crackle late behind it, both from the same
    point in the sky and both through the same distance."""
    y = burst(secs(5.0), rng, size=size, crack=0.8, roll=rng.uniform(2.0, 3.5))
    if crackle:
        c = d.mono(far_crackle(secs(3.0), rng, rng.uniform(40.0, 110.0), rng.uniform(0.5, 1.0), spread=0.0))
        y = d.mono(d.layer([(y, 0.0, 0), (c, rng.uniform(0.25, 0.5), -13)]))
    return far(d.pan(y, rng.uniform(-0.5, 0.5)), metres)


@preset("fireworks", "Distant display", "realistic", "bed", level=-25.0, heard="kept", loops=True,
        use="Fireworks far across town under a night scene; loops")
def fireworks_display_distant(rng):
    """A town display heard from 0.6 to 1.2 km: sixteen shells over 20 s at uneven times, sizes and distances, each a
    burst with its own low rumble and, for half of them, a faint crackle from the same point in the sky. Each shell goes
    through one distance filter (1/distance, the air's top cut: about 2 to 3 kHz here), with no wash and no echo. The
    display is no further off because the crackle, the one cue that says fireworks rather than thunder, has to stay
    audible once it is as dull as the bangs. Shells that run past the end wrap to the start, so it loops without a
    seam."""
    n = secs(20.0)
    out = np.zeros((n, 2))
    at = 0.0
    for i in range(16):
        at += rng.uniform(0.5, 2.0)
        y = _shell_far(rng, rng.uniform(600.0, 1200.0), rng.choice([0.9, 1.1, 1.4, 1.8]), i % 2 == 0)[:n]
        idx = (int((at % 20.0) * SR) + np.arange(len(y))) % n
        np.add.at(out, idx, y)
    return d.finish(out, tail_db=None, fade_in=0, fade_out=0, dc=False)


@preset("fireworks", "Finale barrage", "realistic", "foley", level=-18.0, heard="kept",
        use="End of a fireworks show; builds to three big bangs")
def fireworks_finale(rng):
    """The last eight seconds of a display, heard from the crowd: sixty shells whose spacing tightens from 0.25 s to
    0.07 s (a recorded finale had about 11 countable bangs and snaps a second [M]), half with a lift thump before them
    and most with crackle, ending on three big salutes 0.28 s apart. Each shell, with its thump and its crackle, sits at
    one distance (200 to 320 m) and one direction and goes through one distance filter (1/distance, the air's top cut);
    a haze of crackle that never goes quiet between bangs, as in the recording, and the salutes sit in the middle of the
    display. No echo and no reverb: the tail is the salutes' own low rumble. `end`, the sync point, marks the last
    salute."""
    n = secs(13.0)
    parts, at = [], 0.0
    for i in range(60):
        metres = rng.uniform(200.0, 320.0)
        lead = min(at, rng.uniform(0.3, 0.9)) if rng.random() < 0.5 else 0.0          # the lift thump comes this long before the burst
        shell = [(burst(secs(3.5), rng, size=rng.choice([0.8, 1.0, 1.3]), crack=1.0, roll=rng.uniform(1.2, 2.2)), lead, 0.0)]
        if lead > 0.0:
            shell.append((lift(secs(0.4), rng), 0.0, -7.0))
        if rng.random() < 0.6:
            shell.append((d.mono(far_crackle(secs(2.0), rng, rng.uniform(60.0, 140.0), 0.5, spread=0.0)), lead + 0.3, 1.5))
        parts.append((far(d.pan(d.mono(d.layer(shell)), rng.uniform(-0.7, 0.7)), metres), at - lead, 0.0))
        at += 0.25 * (0.07 / 0.25) ** (i / 59.0) * rng.uniform(0.6, 1.4)
    end = at + 0.5
    haze = far_crackle(secs(end + 1.5), rng, 0.0, 1.0, sparse=40.0, spread=0.7, floor_db=-18.0)   # the recorded finale never goes quiet between bangs
    th = np.arange(len(haze)) / SR
    haze = haze * (np.clip(th / 2.0, 0.3, 1.0) * np.clip((end + 1.5 - th) / 1.5, 0.0, 1.0))[:, None]   # dies away after the salutes
    parts.append((far(haze, 260.0), 0.0, -3.5))
    for k in range(3):
        salute = burst(secs(5.0), rng, size=1.6, crack=1.4, roll=4.0)
        parts.append((far(d.pan(salute, rng.uniform(-0.2, 0.2)), 250.0), end + 0.28 * k - 0.56, 8.0))
    y = d.layer(parts)[:n]
    return d.finish(d.fade(y, 0.0, 2.0), tail_db=None), {"end": end, "start": 0.0}


@preset("fireworks", "Crackling stars, close", "realistic", "foley", level=-26.0, heard="kept",
        use="Crackling sparks after a burst, heard up close")
def fireworks_crackle_close(rng):
    """Only the crackle, close and dry: a random train of tiny bangs (each 1 to 4 ms, centred anywhere from 700 Hz to
    4 kHz, a few loud and most small) whose rate starts at 150 a second and dies away with a 0.9 s time constant,
    leaving stragglers (a decaying Poisson process), spread across the stereo field, with a hint of open air. Each snap
    is separate: crackling stars, not rain or frying. 3.6 s."""
    n = secs(3.6)
    y = clicks(n, rng, 150.0, 0.9, sparse=2.0) * np.clip(1.3 - np.arange(n) / SR / 3.6, 0, 1)[:, None]
    return d.finish(d.reverb(y, t60=0.9, mix=0.1, bright=0.5, seed=97), tail_db=-50.0)
