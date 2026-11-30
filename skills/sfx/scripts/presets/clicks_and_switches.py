"""Clicks and switches: camera shutters, mouse and trackpad clicks, a key, a small device button, toggles and locks.

None of these is a tone. Each is a few separate impacts, a few milliseconds long, exciting one small object, and what
makes it read as a camera or a key is how many impacts there are and how far apart. So every take here is a timeline of
impacts driven through one shared "body" (the object's own resonances). Where a recording could be had, its timings and
spectrum were measured and are written above the takes fitted to it (CAMERA_REF, MOUSE_REF, KEY_REF_A and _B,
BUTTON_REF, DOOR_REF): a mouse press from Wikimedia Commons and an Internet Archive copy of SoundBible effects (48 kbit/s
Opus, so the top octave is not to be trusted). The recordings corrected the first model in three ways: impacts are
shorter than guessed, real mechanisms are blocks of several near-equal impacts rather than one quiet slide and one
clunk, and each object has its own narrow place in the spectrum (a small button near 1.5 kHz, a flat key near 3 kHz).
The interface takes (ui, 8-bit, sci-fi, arcade) are designed sounds laid out with the same timeline helpers.

Times inside this file are in milliseconds; levels of impacts are peak levels in dB relative to the loudest one.
"""
import numpy as np
from scipy import signal

import sfx_dsp as d
from sfx_dsp import SR, secs
from sfx_presets import preset, sound

sound("camera_click", "Camera click and shutter")
sound("mouse_click", "Mouse click")
sound("keyboard_click", "Keyboard click")
sound("light_switch", "Light switch, device button")
sound("toggle_switch", "Toggle on and off")
sound("lock_unlock", "Lock and unlock")


# ---------------------------------------------------------------- helpers
def _ms(ms):
    return max(0, int(round(ms * SR / 1000.0)))


def body(rng, bands, modes=(), seconds=0.2, direct=1.0):
    """Impulse response of a small object: the direct click plus many short-lived resonances.

    bands = (low Hz, high Hz, how many modes, ring time to -60 dB in s, level dB); modes = (Hz, ring time, level dB) for
    a ring that should be heard as itself (a spring, a steel plate). Many crowded modes sound like plastic or wood,
    a few clear ones like metal.
    """
    n = secs(seconds)
    t = np.arange(n) / SR
    ir = np.zeros(n)
    ir[0] = direct
    for lo, hi, count, t60, g in bands:
        f = np.exp(rng.uniform(np.log(lo), np.log(hi), count))[:, None]
        a = (d.db(g) * rng.uniform(0.4, 1.0, count) / np.sqrt(count))[:, None]
        ph = rng.uniform(0, 2 * np.pi, count)[:, None]
        dec = (t60 * rng.uniform(0.6, 1.3, count))[:, None]
        ir += (a * np.exp(-6.908 * t[None, :] / dec) * np.sin(2 * np.pi * f * t[None, :] + ph)).sum(axis=0)
    for f, t60, g in modes:
        ir += d.db(g) * np.exp(-6.908 * t / t60) * np.sin(2 * np.pi * f * t)
    return ir


def hit(rng, ir, hard=0.8, grit_ms=0.3, grit_db=-8.0, bounces=(), lo=None, hi=None):
    """One impact on a body, peak 1. hard sets the contact time (soft = longer = duller); grit is the fraction of a
    millisecond of roughness at the contact; bounces = (ms later, dB) are the chatter of a snap-action contact;
    lo and hi are cut-offs in Hz (lo defaults to 90: pass a lower one for a door or a cabinet)."""
    def tap(scale):
        sig = (0.012 + 1.6 * (1.0 - hard) ** 2) / 4.0 * SR / 1000.0      # contact time sets where the highs roll off
        k = np.arange(-int(4 * sig) - 1, int(4 * sig) + 2)
        p = np.exp(-0.5 * (k / sig) ** 2)
        g = _ms(grit_ms)
        x = np.zeros(max(len(p), g, 1))
        x[:len(p)] += p / p.sum() * scale
        if g > 1:
            nz = rng.standard_normal(g) * np.exp(-np.arange(g) / (g / 3.0))
            x[:g] += nz / np.sqrt(np.sum(nz * nz)) * d.db(grit_db) * scale * 0.5
        return x
    parts = [(0.0, tap(1.0))] + [(ms, tap(d.db(g))) for ms, g in bounces]
    e = np.zeros(max(_ms(ms) + len(x) for ms, x in parts))
    for ms, x in parts:
        e[_ms(ms):_ms(ms) + len(x)] += x
    y = signal.fftconvolve(e, ir)
    y = d.hp(y, lo or 90.0, 2)          # a small object radiates no real bass, and the one-sided contact pulse must not leave a thump
    if hi:
        y = d.lp(y, hi, 2)
    return y / (np.max(np.abs(y)) + 1e-12)


def seq(events):
    """Lay events on a timeline. events = (ms, mono signal, dB)."""
    out = np.zeros(max(_ms(t) + len(x) for t, x, _ in events))
    for t, x, g in events:
        out[_ms(t):_ms(t) + len(x)] += x * d.db(g)
    return out


def rasp(rng, ms, lo, hi, rough=0.0, peak=0.5):
    """Sliding friction: band noise with a hump, and stick-slip unevenness when rough > 0. Peak 1."""
    n = _ms(ms)
    x = d.bp(d.noise(n + 512, rng), lo, hi)[512:]
    env = d.bell_curve(n, peak, 0.28)
    if rough:
        wob = d.lp(rng.standard_normal(n + 512), 180.0)[512:]
        env = env * np.clip(1.0 + rough * wob / (np.std(wob) + 1e-12), 0.05, None)
    y = d.fade(x * env, 0.001, 0.002)
    return y / (np.max(np.abs(y)) + 1e-12)


def motor(rng, ms, f0, f1, ticks=120.0):
    """A small geared motor as two recordings show it (CAMERA_REF): no clean pitch, but a rough band of noise a few
    hundred Hz wide whose centre drifts from f0 to f1 Hz (2-3.5 kHz in a camera), with gear ticks riding on it. Peak 1."""
    n = _ms(ms)
    fc = d.glide(n, f0, f1)
    wob = d.lp(rng.standard_normal(n + 512), 40.0)[512:]
    wob = wob / (np.std(wob) + 1e-12)
    band = d.sweep(d.noise(n, rng), "bp", fc * (1.0 + 0.02 * wob), q=4.0)
    over = d.sweep(d.noise(n, rng), "bp", fc * 2.0, q=3.0)
    floor = d.bp(d.noise(n + 512, rng), 300, 9000)[512:]
    teeth = (0.5 + 0.5 * d.sine(ticks * (1.0 + 0.06 * wob))) ** 4          # gear teeth: short pushes, never quite even
    y = (band + 0.35 * over + 0.15 * floor) * (1.0 + 0.25 * wob) * (0.55 + 0.9 * teeth)
    y = d.fade(y, min(0.008, ms / 4000.0), min(0.006, ms / 4000.0))
    return y / (np.max(np.abs(y)) + 1e-12)


def note(freq, ms, t60, second=-14.0, attack=0.003):
    """A soft interface note: a sine with a little second harmonic and a rounded start."""
    n = _ms(ms)
    return (d.sine(freq, n) + d.db(second) * d.sine(freq * 2.0, n)) * d.perc(n, attack, t60)


def jit(rng, ms, pct=0.06):
    return ms * rng.uniform(1.0 - pct, 1.0 + pct)


def room(x, t60=0.18, mix=0.07, bright=0.4, seed=3):
    """A small dry room, so a 'realistic' take does not sound like it was made inside a computer."""
    return d.reverb(d.stereo(x), t60=t60, mix=mix, bright=bright, pre_delay=0.004, seed=seed)


# ================================================================ camera_click
# Sourced timings: modern curtain travel 2-4 ms; at 1/250 s the second curtain starts ~4 ms after the first so the two
# snaps merge, and below about 1/60 s they separate; mirror up to mirror down (viewfinder blackout) 55-115 ms.
# CAMERA_REF, measured on the only camera recordings that could be had (SoundBible 'Camera click', 48 kbit/s and
# band-limited at 7.5 kHz, so nothing is known above that). It is a motor-driven film camera of unknown make. One frame
# is two impacts 19 ms apart, the first 6-7 dB under the second, then a third 37 ms later at -12 dB. Each is 20 dB down
# in 8-14 ms, roughly flat from 300 Hz to 7 kHz with its peak at 2-5 kHz, and has almost nothing below 300 Hz (-19 to
# -22 dB of the total): there is no low mirror thump at all. Then the wind: 245 ms of rough motor noise whose strongest
# band climbs from 2.9 to 3.45 kHz, 15-20 dB under the impacts, with gear ticks every 5-11 ms. A second recording
# ('Camera shutter click', a compact camera) had its motor band at 1.9-2.3 kHz. No recording of a DSLR could be fetched.
def _camera_body(rng):
    return body(rng, [(120.0, 300.0, 4, 0.03, -9.0), (300.0, 1000.0, 12, 0.03, -1.0), (1000.0, 2000.0, 14, 0.03, -3.0),
                      (2000.0, 4500.0, 24, 0.028, 0.0), (4500.0, 8000, 22, 0.022, 2.0), (8000, 16000, 14, 0.01, -8.0)], seconds=0.15, direct=0.5)


def _slr_shot(rng, ir, exposure_ms=4.0):
    """One SLR frame laid on CAMERA_REF's three events: mirror up, shutter 19 ms later (the loud one), mirror down 37 ms
    after that, then the motor that re-tensions the shutter. Returns (mono, ms of the shutter)."""
    up = jit(rng, 12.0)
    c1 = up + jit(rng, 19.0, 0.04)
    c2 = c1 + exposure_ms
    down = max(c1 + jit(rng, 37.0, 0.04), c2 + 20.0)
    ev = [
        (0.0, hit(rng, ir, 0.8, 0.4, -6, lo=600), -17),                                      # release latch lets go
        (up, hit(rng, ir, 0.85, 1.0, -4, bounces=[(jit(rng, 5.0), -8)], lo=250), -6.5),      # mirror on its top stop
        (c1, hit(rng, ir, 0.97, 0.5, -3, lo=600), 0),                                        # first curtain released
        (c1, rasp(rng, 3.2, 3000, 11000), -14),                                              # blades crossing the gate
        (c1 + 3.2, hit(rng, ir, 0.9, 0.3, -6, lo=800), -6),                                  # first curtain stops
        (c2, hit(rng, ir, 0.97, 0.5, -3, lo=800), -2),
        (c2, rasp(rng, 3.2, 3000, 11000), -15),
        (c2 + 3.2, hit(rng, ir, 0.9, 0.3, -6, lo=800), -7),
        (down, hit(rng, ir, 0.8, 1.2, -4, bounces=[(jit(rng, 7.0), -9)], lo=250, hi=7000), -12),   # mirror back on its rest
    ]
    ev.append((down + 4.0, motor(rng, jit(rng, 70.0), 2600, 3200), -18))
    return seq(ev), c1


@preset("camera_click", "SLR camera shutter", "realistic", "foley", level=-22.0, heard="kept", use="Taking a photo; a full camera click with whirr")
def camera_click_slr_full(rng):
    """Nine impacts through one camera-body resonance, laid on a measured film-camera frame: mirror up, the shutter 19 ms
    later as the loudest event (two curtains 4 ms apart, each a release snap, 3 ms of blade travel and a stop; sourced
    curtain timing), mirror down 37 ms after that at -12 dB, then 70 ms of cocking motor. Band balance and decay follow
    the recording: peak at 2-5 kHz, 20 dB down in about 10 ms, nearly nothing under 300 Hz, so no low thump. The
    reference camera is unidentified and band-limited at 7.5 kHz, so the top octave is a guess. The mark is the
    shutter."""
    x, c1 = _slr_shot(rng, _camera_body(rng))
    return d.finish(room(x)), {"shutter": c1 / 1000.0}


@preset("camera_click", "SLR, slow shutter", "realistic", "foley", level=-22.0, heard="kept", use="A slow, deliberate photo; the shutter snaps twice")
def camera_click_slr_slow(rng):
    """The same SLR with the curtains 66 ms apart (1/15 s), so the two curtain snaps separate, as the sourced timing says
    they do below about 1/60 s: mirror, snap ... snap, mirror, whirr. The mark is the first curtain."""
    x, c1 = _slr_shot(rng, _camera_body(rng), exposure_ms=66.0)
    return d.finish(room(x)), {"shutter": c1 / 1000.0}


@preset("camera_click", "Quiet leaf shutter", "realistic", "foley", level=-27.0, heard="kept", use="Taking a photo quietly; a tiny click, no whirr")
def camera_click_leaf(rng):
    """No mirror: a small release click, then the leaf blades snapping open and shut 8 ms apart (1/125 s) inside a small
    lens barrel (few clear high modes, short ring), then the spring settling; a tiny dry 'tsk', far smaller than the SLR.
    The structure is inferred from the mechanism; no recording was found. The mark is the blades opening."""
    ir = body(rng, [(1400, 5000, 12, 0.012, -3.0), (5000, 17000, 26, 0.008, 0.0), (350, 900, 4, 0.025, -14.0)],
              modes=[(4300.0, 0.03, -16.0), (6900.0, 0.02, -20.0)], seconds=0.1, direct=0.6)
    ev = [(0.0, hit(rng, ir, 0.75, 0.3, -8, hi=6000), -9),          # the release lever
          (14.0, hit(rng, ir, 0.98, 0.2, -6, lo=1500), 0),          # blades open
          (22.0, hit(rng, ir, 0.98, 0.2, -6, lo=1800), -3),         # blades shut, 8 ms later
          (27.0, hit(rng, ir, 0.85, 0.2, -8, lo=1200), -14)]        # spring settles
    return d.finish(room(seq(ev), t60=0.12, mix=0.05)), {"shutter": 0.014}


# ================================================================ mouse_click
# MOUSE_REF, measured on a recording of one mouse press (Commons, 'Computer Mouse Click', close microphone): the press is
# one burst, flat from 300 Hz to 20 kHz with no single ringing pitch, 20 dB down in 4.0 ms; a second, much smaller bump
# follows 7.1 ms later at -17 dB and a third 4 ms after that at -27 dB; all of it is over in 15 ms. Sourced: press and
# release are a pair 10-200 ms apart, release lower; contacts chatter 2-3 times within 0.5-3 ms.
# MOUSE_REF2 (SoundBible 'Mouse double click' 1 and 2): each file is two events, 107 and 144 ms apart, the second within
# 1 dB of the first, a little brighter and longer (20 dB down in 6-9 ms against 4-6 ms), with a small bump 9-11 ms after
# an event at -21 to -24 dB. Whether the two are press and release or two whole clicks cannot be told from the files;
# either way the second event of a pair is nowhere near 7 dB down, so the release here is -2.5 dB.
def _mouse_body(rng):
    # fitted to MOUSE_REF: nearly flat to the top of hearing (energy per band rising with bandwidth), every band gone in the
    # same few ms, and a small low bump from the hand and desk
    return body(rng, [(80, 300, 4, 0.02, -15.0), (300, 1400, 10, 0.012, -8.0), (1400, 6000, 34, 0.011, -2.0), (6000, 19000, 48, 0.010, 6.0)],
                seconds=0.06, direct=1.0)


def _mouse_click(rng, ir, hold_ms=110.0, press_db=0.0, release_db=-2.5, hard=0.97):
    press = [(0.0, hit(rng, ir, hard, 0.35, -5, bounces=[(rng.uniform(0.35, 0.6), -4), (rng.uniform(1.0, 1.5), -9)]), press_db),
             (jit(rng, 7.1), hit(rng, ir, 0.8, 0.4, -6, lo=250), press_db - 17),          # the button plastic landing (measured)
             (jit(rng, 11.2), hit(rng, ir, 0.7, 0.4, -6), press_db - 27)]
    rel = [(hold_ms, hit(rng, ir, hard, 0.5, -5, bounces=[(rng.uniform(0.4, 0.7), -5), (rng.uniform(1.4, 2.2), -9)], lo=400), release_db),
           (hold_ms + jit(rng, 10.0), hit(rng, ir, 0.75, 0.4, -6, lo=300), release_db - 21)]   # button top-stop (measured)
    return seq(press + rel)


@preset("mouse_click", "Single mouse click", "realistic", "foley", level=-27.0, heard="kept", use="Clicking a button in a screen recording; crisp, natural")
def mouse_click_single(rng):
    """Press and release as two events 110 ms apart through one mouse-shell resonance: 'click-click', nearly the same size.
    The press follows MOUSE_REF: a 4 ms broadband burst (three contact chatters inside 1.5 ms), a -17 dB bump 7 ms later
    and a -27 dB one after it. The release follows MOUSE_REF2, where the second event of a pair was within 1 dB of the
    first, slightly longer and brighter: here 2.5 dB down with three chatters and a -21 dB bump 10 ms after. The
    recordings do not say for certain that their second event is the release."""
    return d.finish(_mouse_click(rng, _mouse_body(rng)), fade_out=0.004)


@preset("mouse_click", "Double click", "realistic", "foley", level=-27.0, heard="kept", use="Double-clicking to open a file or app")
def mouse_click_double(rng):
    """Two full clicks from the same mouse: press, release 64 ms later, second press 172 ms after the first, release 58 ms
    after that, a 'cli-ck cli-ck' rhythm. The second click is 1.5 dB softer and each impact is drawn fresh, so the two
    are not copies. Marks: each press."""
    ir = _mouse_body(rng)
    a = _mouse_click(rng, ir, hold_ms=64.0)
    b = _mouse_click(rng, ir, hold_ms=58.0, press_db=-1.5, release_db=-3.5)
    return d.finish(seq([(0.0, a, 0), (172.0, b, 0)]), fade_out=0.004), {"first": 0.0, "second": 0.172}


@preset("mouse_click", "Dull office mouse", "realistic", "foley", level=-27.0, heard="kept", use="Clicking a mouse in a quiet office; duller, softer")
def mouse_click_office(rng):
    """The same press-and-release structure in a cheaper, more damped shell: resonances only up to about 5 kHz, a softer
    contact, more of the hollow shell under it (350-1400 Hz), release 95 ms later; a lower, softer 'tock-tk'. The spectrum
    is inferred (office mice are duller than gaming mice); the structure is as measured."""
    ir = body(rng, [(300, 1300, 12, 0.022, -2.0), (1300, 5200, 30, 0.011, 0.0), (5200, 11000, 16, 0.006, -12.0)], seconds=0.07, direct=0.3)
    return d.finish(_mouse_click(rng, ir, hold_ms=95.0, release_db=-4.0, hard=0.86), fade_out=0.004)


@preset("mouse_click", "Laptop trackpad click", "realistic", "foley", level=-26.0, heard="kept", use="Clicking a laptop trackpad; low and rounded")
def mouse_click_trackpad(rng):
    """A trackpad's physical click: the whole pad is a hinged plate over one dome, so the snap is dull and sits on a low
    thump from the laptop shell (150-600 Hz, 30 ms ring), with the release 110 ms later as a softer, slightly higher
    answer: 'tup ... tp', lower and rounder than any mouse. Built from the mechanism; no recording was found."""
    ir = body(rng, [(150, 600, 9, 0.032, 0.0), (600, 2400, 22, 0.016, -3.0), (2400, 7000, 20, 0.008, -11.0)], seconds=0.1, direct=0.2)
    ev = [(0.0, hit(rng, ir, 0.5, 0.6, -6, bounces=[(1.2, -6)]), 0),
          (jit(rng, 110.0), hit(rng, ir, 0.6, 0.5, -6, lo=350), -8)]
    return d.finish(seq(ev), fade_out=0.006)


@preset("mouse_click", "Tutorial cursor click", "youtube", "accent", level=-22.0, heard="kept", use="Cursor clicks in a tutorial; louder, survives phone speakers")
def mouse_click_youtube(rng):
    """The measured two-event click made bigger for a screen recording, louder and chunkier than a real mouse on purpose:
    mid-forward (1-5 kHz), a short 420 Hz knock under the press so it survives a phone speaker, the release kept but
    10 dB down, lightly saturated, no room."""
    ir = body(rng, [(350, 1000, 8, 0.02, -6.0), (1000, 5000, 34, 0.012, 0.0), (5000, 12000, 20, 0.006, -8.0)],
              modes=[(420.0, 0.03, -9.0)], seconds=0.08, direct=0.5)
    x = _mouse_click(rng, ir, hold_ms=76.0, release_db=-10.0, hard=0.92)
    return d.finish(d.saturate(x * 0.9, 1.8), fade_out=0.004)


# ================================================================ keyboard_click
# Sourced (Asonov and Agrawal): a keystroke is about 100 ms: a push peak, relative silence, a lower release peak.
# KEY_REF_A (SoundBible 'Typing on computer keyboard', a flat membrane or laptop-type board): each press is ONE burst,
# narrow in pitch, nearly all of it at 2.8-3.9 kHz, 20 dB down in 6-8 ms; a bump 11 ms after is -20 dB, and the release
# comes 77-107 ms later at -5.6 dB, 20 dB down in 2 ms. KEY_REF_B ('Keyboard typing slow', a louder desktop board on a
# desk): broad from 300 Hz to 4 kHz with peaks at 1.5-1.75 kHz; the release 100 ms after the press at -6.4 dB.
# The key is built the way the mouse click is: dry, about 0.1 s, two compact events (down and up, each 20 dB down in
# about 5 ms, with one small after-bump), centred near 2 kHz, where a real key is strongest (the sfx-kit's letter key:
# 1.5 kHz going down and 2.1 kHz coming up; the two recorded boards 1.5-1.75 and 2.8-3.9 kHz).
def _key_bodies(rng, f=2000.0):
    """The key going down (strongest round f, falls 20 dB in about 5 ms) and coming back up (half an octave higher, about
    3 ms), the relation the kit letter keys and the recorded small buttons all show."""
    down = body(rng, [(f * 0.2, f * 0.55, 6, 0.018, -5.0), (f * 0.55, f * 0.8, 8, 0.02, -6.0), (f * 0.8, f * 1.4, 16, 0.021, 0.0),
                      (f * 1.4, f * 2.4, 14, 0.012, -7.0), (f * 2.4, f * 5.0, 14, 0.006, -17.0)], seconds=0.06, direct=0.12)
    u = f * 1.38
    up = body(rng, [(u * 0.5, u * 0.8, 6, 0.01, -6.0), (u * 0.8, u * 1.3, 14, 0.012, 0.0), (u * 1.3, u * 2.4, 12, 0.007, -8.0),
                    (u * 2.4, u * 4.0, 10, 0.004, -18.0)], seconds=0.04, direct=0.1)
    return down, up


def _loudest_ms(x):
    """Peak of the 1 ms RMS envelope, the measure the reference levels were taken with (a peak-normalised hit can be
    6 dB louder or softer than another by this measure, depending on how its modes happen to line up)."""
    k = _ms(1.0)
    return np.sqrt(np.max(np.convolve(x * x, np.ones(k) / k, mode="same"))) + 1e-12


def _key_click(rng, down, up, hold_ms=80.0, up_db=-6.5):
    """Down and up and nothing else: each one burst with its contact chatter inside a millisecond, plus the -20 dB bump
    11 ms after the press that KEY_REF_A shows. No touch, no desk, no room."""
    ev = [(0.0, hit(rng, down, 0.95, 0.35, -5, bounces=[(rng.uniform(0.3, 0.6), -6)], lo=300, hi=8000), 0.0),
          (jit(rng, 11.0), hit(rng, down, 0.75, 0.4, -6, lo=400, hi=6000), -20.0),
          (hold_ms, hit(rng, up, 0.95, 0.3, -6, bounces=[(rng.uniform(0.3, 0.5), -8)], lo=600, hi=9000), up_db)]
    return seq([(t, x / _loudest_ms(x), g) for t, x, g in ev])


LEAD = 1.5      # ms of silence before the first key, so finish()'s 1 ms fade-in does not take 4 dB off the press


@preset("keyboard_click", "Single key click", "realistic", "foley", level=-27.0, heard="kept", use="One key pressed in a screen recording or scene")
def keyboard_click_key(rng):
    """Two compact events and nothing else, dry: 'tk ... tik'. The key landing is one burst strongest round 1.8-2 kHz,
    where real keys measure, 20 dB down in about 5 ms, with its contact chatter inside a millisecond and a -20 dB bump
    11 ms later; the key coming back up follows 80 ms later, 6.5 dB quieter, half an octave higher and shorter. Gap,
    release level and the step up in pitch follow the sfx-kit's letter key and the two recorded boards; the body itself
    is fitted, not recorded. Marks: down and up."""
    down, up = _key_bodies(rng)
    return d.finish(seq([(LEAD, _key_click(rng, down, up), 0)]), fade_out=0.004), {"down": LEAD / 1000.0, "up": (LEAD + 80.0) / 1000.0}


# ================================================================ light_switch
# BUTTON_REF (SoundBible 'Tiny button push', 'Click on', 'Button click off'): a small button is narrow in pitch. The
# press sits almost entirely at 1-2 kHz (peak near 1.5 kHz, every other band 26 dB or more down), 20 dB down in
# 3.5-6 ms, with a -21 dB bump 8.8 ms later. The release comes 90-200 ms later at nearly the SAME level (-0.3 to -4 dB)
# and about half an octave higher (2.3-2.7 kHz).
@preset("light_switch", "Soft device button", "realistic", "foley", level=-27.0, heard="kept", use="Pressing a small button on a gadget or remote")
def light_switch_soft_button(rng):
    """Fitted to BUTTON_REF: the press as one narrow burst near 1.5 kHz, 20 dB down in 5 ms, a -21 dB bump 8.8 ms later,
    and the release 95 ms after the press, only 1 dB quieter and half an octave higher (2.4 kHz): two small pitched
    ticks, low then high, 'tok-tik'."""
    down = body(rng, [(1350, 1900, 12, 0.014, 0.0), (300, 1300, 6, 0.012, -22.0), (1900, 4000, 8, 0.008, -20.0)], seconds=0.06, direct=0.05)
    up = body(rng, [(2100, 2700, 12, 0.012, 0.0), (1000, 2100, 6, 0.01, -14.0), (2700, 5000, 8, 0.007, -18.0)], seconds=0.06, direct=0.05)
    ev = [(0.0, hit(rng, down, 0.85, 0.4, -6, bounces=[(0.7, -7)], lo=300), 0),
          (jit(rng, 8.8), hit(rng, down, 0.7, 0.3, -6, lo=300), -21),
          (jit(rng, 95.0), hit(rng, up, 0.9, 0.3, -6, lo=600), -1)]
    return d.finish(seq(ev), fade_out=0.004)


# ================================================================ toggle_switch
def _toggle_stroke(rng, ir, on=True):
    """A bat-handle toggle: the lever is pushed (quiet), goes over centre, and its metal stop is the bright event."""
    lead = 16.0 if on else 12.0
    ev = [(0.0, rasp(rng, lead, 1200, 6000, rough=0.5, peak=0.8), -22),
          (lead, hit(rng, ir, 0.99, 0.25, -5, bounces=[(0.4, -3), (1.2, -7)], lo=1500), -4),          # contact rocker flips
          (lead + (6.5 if on else 8.0), hit(rng, ir, 0.92 if on else 0.82, 0.4, -4, bounces=[(1.8, -10)], lo=110), 0),   # lever on its stop
          (lead + jit(rng, 19.0), hit(rng, ir, 0.6, 0.5, -6, lo=110, hi=2500), -6),                # the panel answering
          (lead + jit(rng, 32.0), hit(rng, ir, 0.6, 0.4, -6, lo=110, hi=2000), -10)]
    return seq(ev), lead


@preset("toggle_switch", "Metal panel toggle", "realistic", "foley", level=-23.0, heard="kept", use="Flipping a switch on a machine or control panel")
def toggle_switch_metal_pair(rng):
    """A bat-handle toggle on a metal panel, on then off: a faint lever scrape, the contact rocker flipping (three
    chatters), the lever hitting its metal stop 6 ms later with a short, thin steel ring at 3.4 and 9.8 kHz, and the panel
    answering twice in the next 30 ms with a low knock; a crisp metallic 'tik-CLACK'. Off, 0.55 s later, is the same
    switch re-tuned 8 percent lower with a softer stop. A recording of a toggle showed a cluster of about five impacts
    over 35 ms with much energy under 300 Hz; the cluster and the low knock follow it, the rest is inferred. Marks: each
    contact flipping."""
    ir = body(rng, [(130, 320, 4, 0.05, -6.0), (320, 1600, 14, 0.04, -2.0), (1600, 5500, 26, 0.02, 0.0), (5500, 12000, 22, 0.01, -5.0)],
              modes=[(3400.0, 0.05, -18.0), (9800.0, 0.08, -28.0)], seconds=0.16, direct=0.8)
    a, la = _toggle_stroke(rng, ir, True)
    b, lb = _toggle_stroke(rng, signal.resample(ir, int(len(ir) * 1.08)), False)
    x = seq([(0.0, a, 0), (550.0, b, -1.5)])
    return d.finish(room(x, t60=0.2, mix=0.07)), {"on": la / 1000.0, "off": (550.0 + lb) / 1000.0}


@preset("toggle_switch", "Two-note on and off", "ui", "feedback", level=-22.0, heard="kept", use="Flipping a setting on or off; musical")
def toggle_switch_ui_notes(rng):
    """The pair as mirrored notes of one soft instrument (a sine with a little second harmonic, a 1 ms noise speck on each
    start): on is C6 then G6, 60 ms apart; off, 0.5 s later, is G6 then C6, 3 dB quieter and darker (low-passed at
    4.5 kHz). Same timbre and envelope, mirrored pitch, as published advice on paired interface sounds recommends; that
    up means on is convention, not sourced."""
    def pair(f1, f2):
        speck = d.bp(d.noise(_ms(6), rng), 2500, 7000) * d.perc(_ms(6), 0.0002, 0.004)
        return seq([(0.0, note(f1, 120, 0.11), 0), (0.0, speck, -16), (60.0, note(f2, 170, 0.16), -1), (60.0, speck, -18)])
    on, off = pair(1046.5, 1568.0), d.lp(pair(1568.0, 1046.5), 4500, 2)
    return d.finish(seq([(0.0, on, 0), (500.0, off, -3)])), {"on": 0.0, "off": 0.5}


@preset("toggle_switch", "Soft tick on and off", "ui", "feedback", level=-23.0, heard="kept", use="Flipping a setting on or off; subtle, no notes")
def toggle_switch_ui_tick(rng):
    """A non-musical pair: one small rounded 'tock' (a 35 ms damped sine with a click front) whose pitch flicks up from
    620 to 980 Hz for on and, 0.45 s later, down from 820 to 500 Hz for off, 3 dB quieter. The same object nudged two
    ways, no notes."""
    def tock(f0, f1):
        n = _ms(45)
        body_ = d.sine(d.glide(n, f0, f1, 0.6)) * d.perc(n, 0.0008, 0.035)
        front = d.bp(d.noise(n, rng), 1800, 5500) * d.perc(n, 0.0002, 0.004)
        return d.lp(body_ + front * 0.5, 7000, 2)
    return d.finish(seq([(0.0, tock(620.0, 980.0), 0), (450.0, tock(820.0, 500.0), -3)])), {"on": 0.0, "off": 0.45}


@preset("toggle_switch", "8-bit arpeggio", "8-bit", "feedback", level=-22.0, heard="kept", use="Toggling an option in a retro game menu")
def toggle_switch_8bit(rng):
    """One square channel at 25 percent width playing three stepped notes 35 ms each: C5 E5 G5 for on, then 0.4 s later
    G5 E5 C5 for off, with the chip's stepped volume and no room. Drawn here as plain squares (not sfx_chip's voices) as
    it was kept, through a 120 Hz high-pass: consoles were AC-coupled, so a lopsided wave leaves no thump."""
    def arp(freqs):
        parts = []
        for k, f in enumerate(freqs):
            n = _ms(35 if k < 2 else 70)
            parts.append((k * 35.0, d.square(f, n, width=0.25) * (np.floor(np.linspace(1, 0, n, endpoint=False) * 5 + 3) / 7), 0))
        return seq(parts)
    x = seq([(0.0, arp([523.25, 659.25, 783.99]), 0), (400.0, arp([783.99, 659.25, 523.25]), -2)])
    return d.finish(d.hp(x, 120.0, 1), fade_in=0.0003, fade_out=0.003), {"on": 0.0, "off": 0.4}


@preset("toggle_switch", "Cockpit toggle with whine", "sci-fi", "feedback", level=-21.0, heard="kept", use="Switching on a system in a spaceship cockpit")
def toggle_switch_scifi(rng):
    """A hard panel-switch click (the metal toggle's contact and stop, 3 ms apart) followed by the system answering: for
    on, an FM tone rising from 400 to 1400 Hz over 180 ms with a filtered-noise breath; for off, 0.6 s later, the same
    falling from 1100 to 260 Hz and fading. A short metallic room. Click first, then the machine reacts."""
    ir = body(rng, [(700, 2000, 10, 0.03, -5.0), (2000, 7000, 26, 0.016, 0.0), (7000, 15000, 20, 0.008, -5.0)],
              modes=[(3900.0, 0.05, -15.0)], seconds=0.12, direct=0.8)

    def one(f0, f1, on):
        clickx = seq([(0.0, hit(rng, ir, 0.99, 0.25, -5, bounces=[(0.5, -4)], lo=1500), -4), (3.0, hit(rng, ir, 0.93, 0.4, -4), 0)])
        n = _ms(190)
        env = d.bell_curve(n, 0.6 if on else 0.15, 0.3) * d.fade(np.ones(n), 0.005, 0.03)
        whine = d.fm(d.glide(n, f0, f1, 0.8 if on else 1.2), 2.0, 1.5 * env) * env
        breath = d.sweep(d.noise(n, rng), "bp", d.glide(n, f0 * 3, f1 * 3), q=3.0) * env
        return seq([(0.0, clickx, 0), (8.0, whine, -11), (8.0, breath, -15)])
    x = seq([(0.0, one(400.0, 1400.0, True), 0), (600.0, one(1100.0, 260.0, False), -1)])
    return d.finish(d.reverb(d.stereo(x), t60=0.35, mix=0.12, bright=0.7, pre_delay=0.006, seed=9)), {"on": 0.0, "off": 0.6}


# ================================================================ lock_unlock
# DOOR_REF (SoundBible 'Door unlock'): not a quiet slide and then one clunk. The unlocking is a block about 90 ms long of
# some ten impacts roughly 10 ms apart, all within 5 dB of each other, the loudest near the middle and at the end,
# stopping abruptly (20 dB down 25-50 ms after the last). Broad and low-centred (share by band from 40 Hz up: -5 -5 -8
# -9 -13 -18 dB).
def _door_body(rng, weight=1.0):
    # a metal lock case set in a door slab: the slab is the low part, the case and strike plate the clatter on top
    return body(rng, [(60 / weight, 300 / weight, 8, 0.12 * weight, -1.0), (300, 1000, 20, 0.07, 0.0), (1000, 2000, 20, 0.04, 1.0),
                      (2000, 4000, 20, 0.03, 1.0), (4000, 8000, 18, 0.02, -3.0), (8000, 14000, 12, 0.01, -10.0)],
                seconds=0.4 * weight, direct=0.3)


def _bolt(rng, ir, slide_ms):
    """A deadbolt drawn back by its thumb-turn, as DOOR_REF: a block of near-equal impacts about 10 ms apart over the rasp
    of the bolt sliding, then the thumb-turn's spring. Returns (mono, ms of the last impact, which is the bolt reaching
    its stop)."""
    count = max(4, int(round(slide_ms / 10.0)) + 1)
    ev, t = [(0.0, rasp(rng, slide_ms, 400, 4000, rough=0.7, peak=0.5), -13)], 0.0
    for k in range(count):
        last = k == count - 1
        g = 0.0 if last else (-0.5 if k == count // 2 else rng.uniform(-5.0, -1.5))
        ev.append((t, hit(rng, ir, rng.uniform(0.8, 0.93), 0.8, -4, bounces=[(rng.uniform(1.2, 2.5), -6)], lo=60), g - 1.5))
        if not last:
            t += jit(rng, 10.0, 0.15)
    ev.append((t + jit(rng, 30.0), hit(rng, ir, 0.8, 0.3, -6, lo=500), -15))                 # thumb-turn spring settles
    return seq(ev), t


@preset("lock_unlock", "'Unlocked' reward", "arcade", "jingle", level=-20.0, heard="kept", use="Unlocking a new level, item or achievement")
def lock_unlock_game_unlocked(rng):
    """A game or app unlock: a short bolt drawing back with its clunk (the measured door bolt tightened to 40 ms, with a 150
    to 90 Hz thump), then 110 ms later three bell notes rising G5, C6, E6 at 65 ms steps (struck-bar partials 1 : 2.76 :
    5.4, half-second ring) with a little sparkle above 6 kHz. The clunk says 'lock', the notes say 'yours now'. Marks:
    the clunk and the first bell."""
    ir = _door_body(rng, weight=0.8)
    b, tb = _bolt(rng, ir, slide_ms=40.0)
    thump = d.sine(d.glide(_ms(110), 150.0, 90.0)) * d.perc(_ms(110), 0.002, 0.1)
    t0 = (tb + 110.0) / 1000.0
    parts = [(d.stereo(seq([(0.0, b, 0), (tb, thump, -8)])), 0, 0)]
    for k, f in enumerate((783.99, 1046.5, 1318.5)):
        n = secs(0.7)
        bell = d.modal([f, f * 2.76, f * 5.4], [0.55, 0.3, 0.14], [1.0, 0.35, 0.15], n, rng, hardness=0.75)
        parts.append((d.pan(bell, (-0.3, 0.0, 0.3)[k]), t0 + 0.065 * k, -6 + 1.0 * k))
    n = secs(0.5)
    spark = d.granular(d.sine(7000.0, secs(0.05)) * d.perc(secs(0.05), 0.001, 0.04), 0.35, rng, grain=0.02, density=45, pitch_spread=7.0)
    parts.append((spark * d.fade(np.ones(len(spark)), 0.02, 0.25)[:, None], t0 + 0.1, -26))
    x = d.layer(parts)
    return d.finish(d.reverb(x, t60=0.7, mix=0.12, bright=0.6)), {"clunk": tb / 1000.0, "chime": t0}


@preset("lock_unlock", "App lock and unlock", "ui", "feedback", level=-22.0, heard="kept", use="Locking or unlocking a phone or app screen")
def lock_unlock_ui_pair(rng):
    """A designed pair for a screen or smart lock, not a mechanism: one soft latch 'tock' (a damped sine falling 520 to
    380 Hz with a click front) plus two notes of a soft tone. Lock closes downward, E5 to B4, the second note damped short
    like something shutting; unlock, 0.6 s later, opens upward, B4 to E5, the second note left to ring. Follows the
    sourced advice that the two should be a coherent, confident pair; the direction is convention."""
    def latch():
        n = _ms(40)
        return d.sine(d.glide(n, 520.0, 380.0)) * d.perc(n, 0.0006, 0.03) + d.bp(d.noise(n, rng), 1500, 5000) * d.perc(n, 0.0002, 0.004) * 0.5
    lock = seq([(0.0, latch(), 0), (15.0, note(659.25, 110, 0.1), -6), (85.0, note(493.88, 110, 0.07), -6)])
    unlock = seq([(0.0, latch(), -2), (15.0, note(493.88, 110, 0.1), -6), (85.0, note(659.25, 260, 0.24), -5)])
    return d.finish(d.lp(seq([(0.0, lock, 0), (600.0, unlock, 0)]), 6500, 2)), {"lock": 0.0, "unlock": 0.6}
