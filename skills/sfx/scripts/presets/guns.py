"""Guns in games: 8-bit, 16-bit and modern 2D-game shots, an 8-bit silenced shot and an 8-bit missile.

Every one is a game sound: short, dry, plainly synthetic noise with a hard front and a low punch. None is a realistic
gun.

The 8-bit takes model the NES noise channel (its sixteen clock rates, one value per video frame) directly with sfx_dsp,
not with sfx_chip, whose oversampled channels give different samples; they keep the samples they were kept with.
"""
from math import gcd

import numpy as np
from scipy import signal

import sfx_dsp as d
from sfx_dsp import SR, secs
from sfx_presets import preset, sound

sound("gunshot", "Gunshot")
sound("silenced_shot", "Silenced shot")
sound("missile", "Missile, rocket")


def unit(x):
    return x / (np.max(np.abs(x)) + 1e-12)


def chip_noise(rate, n, rng):
    """1-bit noise that takes a new value `rate` times a second (number or per-sample curve): a console noise channel."""
    r = np.full(n, float(rate)) if np.isscalar(rate) else np.asarray(rate, dtype=float)
    idx = np.floor(np.cumsum(r) / SR).astype(int)
    return rng.choice([-1.0, 1.0], idx[-1] + 2)[idx]


def held_noise(rate, n, rng):
    """Like chip_noise but each held value is any level, not just +1 or -1: the noise of sfxr-style game synths, which
    falls in pitch as its rate falls without the 1-bit grit of a console channel."""
    r = np.full(n, float(rate)) if np.isscalar(rate) else np.asarray(rate, dtype=float)
    idx = np.floor(np.cumsum(r) / SR).astype(int)
    return rng.uniform(-1.0, 1.0, idx[-1] + 2)[idx]


# the sixteen clock rates of the NES noise channel (NTSC), fastest first
NES_NOISE = 1789773.0 / np.array([4, 8, 16, 32, 64, 96, 128, 160, 202, 254, 380, 508, 762, 1016, 2034, 4068])


def held(values, n, hz=60.0):
    """A control curve that changes only `hz` times a second: old consoles set their sound once per video frame."""
    v = np.asarray(values, dtype=float)
    return v[np.minimum((np.arange(n) * hz / SR).astype(int), len(v) - 1)]


def frames(count, hz=60.0):
    return secs(count / hz)


def lofi(x, rate=16000, bits=8):
    """Down to a low sample rate and few bits and back: the soft, grainy top end of a small sample memory."""
    g = gcd(SR, rate)
    y = signal.resample_poly(unit(x), rate // g, SR // g, axis=0)
    q = 2.0 ** (bits - 1)
    return signal.resample_poly(np.round(y * q) / q, SR // g, rate // g, axis=0)[:len(x)]


# ================================================================ gunshot
@preset("gunshot", "8-bit light shot", "8-bit", "feedback", level=-21.0, heard="kept", use="Player fires a pistol, 8-bit game")
def gunshot_8bit_noise(rng):
    """One NES-style noise channel: the clock steps down the console's own rate table once per frame (28 kHz to 1.8 kHz)
    while a 4-bit volume falls over 16 frames, an envelope shaped after sfxr's (23 ms held with punch, then decay). A
    'pshh' with a hard front; for rapid fire, the first eight frames are the sound."""
    idx = [4, 5, 6, 7, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 13]
    vol = [15, 15, 13, 11, 9, 8, 7, 6, 5, 4, 3, 3, 2, 2, 1, 1]
    n = frames(len(idx))
    return d.finish(chip_noise(held(NES_NOISE[idx], n), n, rng) * held(vol, n) / 15.0, fade_in=0.0, fade_out=0.002, tail_db=None)


@preset("gunshot", "8-bit heavy shot", "8-bit", "feedback", level=-20.0, heard="kept", use="Shotgun or cannon fires, 8-bit game; heavier")
def gunshot_8bit_heavy(rng):
    """Two channels: the triangle (16-step, no volume control) falls from 196 to 44 Hz in eight frames and cuts, the trick
    chip composers use for a kick, under a slower, lower noise burst (9 kHz to 880 Hz over 22 frames). The shotgun or
    cannon of the same game as `gunshot_8bit_noise`; on small speakers the triangle's fall is the only weight there is."""
    idx = [8, 9, 10, 11, 12, 12, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14]
    vol = [15, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1]
    n = frames(len(idx))
    nz = chip_noise(held(NES_NOISE[idx], n), n, rng) * held(vol, n) / 15.0
    tri = np.round(d.triangle(held([196, 147, 110, 82, 65, 55, 49, 44], n)) * 7.5) / 7.5
    tri[frames(8):] = 0.0
    return d.finish(nz * 0.7 + tri * 0.8, fade_in=0.0, fade_out=0.002, tail_db=None)


@preset("gunshot", "16-bit shot with echo", "16-bit", "feedback", level=-20.0, heard="kept", use="Gun fires, 16-bit game; short echo after")
def gunshot_16bit_sampled(rng):
    """A 45 ms noise crack over a sine thump falling 150 to 40 Hz in 100 ms [I], played back as a 16 kHz 8-bit sample and
    given a console-style echo: 96 ms repeats, low-passed, a brief stutter behind the shot rather than a room. (A sample
    and a plain delay, not sfx_snes's 32 kHz stage and echo, which give different samples.)"""
    n = secs(0.3)
    t = np.arange(n) / SR
    crack = d.hp(rng.standard_normal(n), 600.0) * (np.exp(-t / 0.012) + 0.25 * np.exp(-t / 0.06))
    thump = d.sine(40.0 + 110.0 * np.exp(-t / 0.035)) * np.exp(-t / 0.04)
    x = lofi(np.tanh(unit(crack) * 1.5 + thump * 0.3), 16000, 8)
    wet = d.delay(d.lp(x, 3500.0, 2), time=0.096, feedback=0.35, mix=1.0, tail=0.45)
    return d.finish(d.layer([(x, 0, 0), (d.pan(wet, 0.25), 0, -11)]), fade_in=0.0002, fade_out=0.03)


def _arcade_shot(rng, seconds, clock, clock_tau, hold, tau, crack_tau, kick, kick_db, low_db=None, drive=2.5):
    """A 2D-game shot made the way the 8-bit shots are, at full resolution: held noise whose rate falls fast (the 'pchh'
    that drops in pitch), a crack of a millisecond or two on the front, a short punch under it, one soft clipper. No room.

    clock is (start, end) in Hz; kick is (start Hz, end Hz, decay s). The kick's pitch falls in about 6 ms whatever its
    decay, so it lands as a punch and not as a tom's audible glide.
    """
    n = secs(seconds)
    t = np.arange(n) / SR
    env = np.where(t < hold, 1.0, np.exp(-(t - hold) / tau))
    body = held_noise(clock[1] + (clock[0] - clock[1]) * np.exp(-t / clock_tau), n, rng) * env
    crack = d.hp(rng.standard_normal(n), 2000.0, 2) * np.exp(-t / crack_tau)
    punch = d.sine(kick[1] + (kick[0] - kick[1]) * np.exp(-t / 0.006)) * np.minimum(t / 0.0005, 1.0) * np.exp(-t / kick[2])
    parts = [(unit(body), 0, 0), (unit(crack), 0, -4), (unit(punch), 0, kick_db)]
    if low_db is not None:                                     # weight from low noise, not from a longer, lower sine
        parts.append((unit(d.lp(rng.standard_normal(n), 400.0, 2) * env), 0, low_db))
    return d.saturate(unit(d.mono(d.layer(parts))), drive)


@preset("gunshot", "Arcade pistol", "arcade", "feedback", level=-20.0, heard="kept", use="Player fires a pistol, modern 2D shooter")
def gunshot_arcade_pistol(rng):
    """The 8-bit shots at full resolution: short, dry, plainly synthetic noise with a hard front and a low punch. Noise
    held at a rate falling from 18 kHz to 1.8 kHz (time constant 25 ms), so the 'pchh' drops in pitch as the console
    channel's does but smoothly and without 1-bit grit; it holds 12 ms and decays with a 40 ms time constant; a 1.5 ms
    crack on the front, a 160 to 58 Hz punch, one soft clipper. No room, about 0.25 s."""
    return d.finish(_arcade_shot(rng, 0.3, (18000.0, 1800.0), 0.025, 0.012, 0.04, 0.0015, (160.0, 58.0, 0.05), -5.0, drive=2.5),
                    fade_in=0.0002, fade_out=0.03)


@preset("gunshot", "Arcade shotgun", "arcade", "feedback", level=-19.0, heard="kept", use="Player fires a shotgun, modern 2D shooter; heavier")
def gunshot_arcade_shotgun(rng):
    """The arcade pistol made bigger the way `gunshot_8bit_heavy` is bigger than `gunshot_8bit_noise`: the noise rate
    falls lower and slower (12 kHz to 700 Hz, time constant 60 ms), holds 25 ms and decays over 100 ms, the crack is
    3 ms, and the weight is a layer of noise under 400 Hz, with only a short, barely falling 75 to 50 Hz punch under it
    (a falling low sine reads as a tom), and harder clipping. No room, about 0.5 s."""
    return d.finish(_arcade_shot(rng, 0.6, (12000.0, 700.0), 0.06, 0.025, 0.1, 0.003, (75.0, 50.0, 0.06), -6.0, low_db=3.0, drive=3.0),
                    fade_in=0.0002, fade_out=0.1)


@preset("gunshot", "Arcade rifle, rapid fire", "arcade", "feedback", level=-21.0, heard="kept", use="Machine gun in a 2D game; one per bullet")
def gunshot_arcade_rapid(rng):
    """One shot of an automatic rifle in the arcade family, short enough to repeat ten or more times a second: the noise
    rate falls 24 kHz to 3.5 kHz (time constant 15 ms), holds 5 ms and decays with a 20 ms time constant (about 40 dB
    down at 100 ms), a 1 ms crack, a small 200 to 80 Hz punch. No room, about 0.15 s. Place one per bullet."""
    return d.finish(_arcade_shot(rng, 0.16, (24000.0, 3500.0), 0.015, 0.005, 0.02, 0.001, (200.0, 80.0, 0.025), -7.0, drive=2.5),
                    fade_in=0.0002, fade_out=0.02)


# ================================================================ silenced_shot
@preset("silenced_shot", "8-bit silenced shot", "8-bit", "feedback", level=-24.0, heard="kept", use="Silenced pistol in an 8-bit stealth game")
def silenced_shot_8bit(rng):
    """The noise channel at its slow clock rates (2.3 kHz and under) for three frames at low volume, after one frame of a
    rising narrow pulse: the smallest possible 'pft', 50 ms and quiet by design."""
    n = frames(4)
    nz = chip_noise(held(NES_NOISE[[12, 12, 13, 14]], n), n, rng) * held([0, 8, 5, 2], n) / 15.0
    blip = d.square(held([880, 880, 880, 880], n) * (1.0 + np.arange(n) / frames(1)), n, width=0.125) * held([5, 0, 0, 0], n) / 15.0
    return d.finish(nz + blip, fade_in=0.0, fade_out=0.002, tail_db=None)


# ================================================================ missile
@preset("missile", "8-bit missile", "8-bit", "feedback", level=-22.0, heard="kept", use="A missile launches, retro game")
def missile_8bit(rng):
    """Noise channel plus one pulse: three frames of slow loud noise for ignition, the clock stepping faster for 12
    frames as it accelerates, then slower again while the 4-bit volume runs down over 40 frames; a thin 12.5% pulse
    climbs a semitone and a half per frame under it for the first third of a second. The rising pulse says 'launch';
    without it this is an explosion. Under 1 s."""
    idx = [13, 12, 11] + [10, 10, 9, 9, 8, 8, 7, 7, 6, 6, 5, 5] + list(np.repeat([5, 6, 7, 8, 9, 10, 11, 12], 5))
    vol = [15, 15, 15] + [12] * 12 + list(np.round(np.linspace(12, 1, 40)))
    n = frames(len(idx))
    nz = chip_noise(held(NES_NOISE[idx], n), n, rng) * held(vol, n) / 15.0
    notes = 220.0 * 2.0 ** (np.arange(20) / 12.0 * 1.5)
    pv = np.concatenate([np.round(np.linspace(11, 4, 20)), np.zeros(len(idx) - 20)])
    pulse = d.square(held(np.concatenate([notes, np.full(len(idx) - 20, notes[-1])]), n), n, width=0.125) * held(pv, n) / 15.0
    return d.finish(nz * 0.55 + pulse * 0.9, fade_in=0.0, fade_out=0.002, tail_db=None)
