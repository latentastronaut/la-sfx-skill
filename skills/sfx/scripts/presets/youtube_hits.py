"""YouTube edit punctuation, part one: dings for text, dissonant toms, deep bloops, ominous booms and sonar pings.

These sit under a talking voice and are heard on phones, so most takes are dry and short and carry something above
250 Hz; the phone-ready takes put a low hit's weight into overtones a phone speaker can play.

In the notes on how each is made, [S] marks a value a published source states, [M] one measured from a reference (a
recording, or one of the sfx-kit's designed sounds; used as a reference only, no samples taken), and [I] a guess.
"""
import numpy as np
from scipy import signal

import sfx_dsp as d
from sfx_bars import bar
from sfx_dsp import SR, secs
from sfx_presets import preset, sound

sound("ding_text", "Ding")
sound("dissonant_tom", "Dissonant tom")
sound("deep_bloop", "Deep bloop")
sound("ominous_boom", "Ominous boom")
sound("sonar_ping", "Sonar ping")

T60 = 6.908          # an exponential decay with time constant tau falls 60 dB in 6.908 * tau
BAR = (1.0, 2.756, 5.404, 8.933)                     # a bar free at both ends [S] (sfx_bars.BAR rounds the last to 8.93)


def burst(n, rng, lo, hi, seconds, gain_db, color="white"):
    """The noise of a strike: a band of noise that lasts `seconds`, in an array n long. gain_db is its peak.

    Not sfx_bars.strike, which scales by a fixed factor and starts its filter cold: this one is normalised to its peak
    and lets the filter settle first."""
    k = min(n, secs(seconds * 4))
    y = np.zeros(n)
    b = d.bp(d.noise(k + 256, rng, color), lo, hi)[256:] * d.perc(k, 0.0003, seconds)   # the filter settles before the part used
    y[:k] = b / np.max(np.abs(b)) * d.db(gain_db)
    return y


def drum(f0, n, ratios=(1.0,), amps=(1.0,), taus=(0.045,), snap=1.0, snap_tau=0.003, settle=0.12, settle_tau=0.04, curve=None):
    """A drum body: decaying sines that all follow one pitch curve.

    The default curve is the 808 one: about double the pitch for the first few ms (`snap`, a crisp attack that is
    not heard as a glide), then a small settle downward. Pass `curve` (a multiplier per sample) for any other bend.
    """
    tt = np.arange(n) / SR
    c = 1.0 + snap * np.exp(-tt / snap_tau) + settle * np.exp(-tt / settle_tau) if curve is None else curve
    return sum(a * d.sine(f0 * r * c) * np.exp(-tt / tau) for r, a, tau in zip(ratios, amps, taus))


def tom808(f0, n, rng, tau=0.045, drive=1.4):
    """The 808 tom: a bent sine, quiet pink noise that outlasts it, a trigger click."""
    tt = np.arange(n) / SR
    pink = d.lp(d.noise(n, rng, "pink"), 1200) * np.exp(-tt / (tau * 1.6)) * 3.0 * d.db(-22)
    click = np.zeros(n)
    click[0] = 1.0
    return d.saturate(drum(f0, n, taus=(tau,)) + pink + d.hp(click, 2000) * d.db(-18), drive)


def fm_os(carrier, ratio, index, n):
    """d.fm computed at twice the sample rate, so a bright bell's upper sidebands are filtered off instead of folding back."""
    up = lambda v: v if np.isscalar(v) else np.repeat(np.asarray(v, dtype=float), 2)
    t2 = np.arange(2 * n) / (2.0 * SR)
    y = np.sin(2 * np.pi * carrier * t2 + up(index) * np.sin(2 * np.pi * carrier * ratio * t2))
    return signal.resample_poly(y, 1, 2)[:n]


def wrap(x, n):
    """Fold everything after n samples back onto the start, so a tail that outlasts a loop rings over its next pass."""
    out = np.zeros((n,) + x.shape[1:])
    for i in range(0, len(x), n):
        seg = x[i:i + n]
        out[:len(seg)] += seg
    return out


def ping(f, n, tau, attack=0.004, fall=0.0, second_db=-20.0):
    """A sonar-style tone: a sine with a little second harmonic, a rounded attack, and a pitch that may sag by `fall`."""
    tt = np.arange(n) / SR
    c = f * (1.0 - fall * (1.0 - np.exp(-tt / 0.25)))
    return (d.sine(c) + d.db(second_db) * d.sine(2.0 * c)) * d.perc(n, attack, T60 * tau)


def norm(x):
    return x / (np.max(np.abs(x)) + 1e-12)


def stick(n, rng, crack_db, air_db, crack_t60, air_t60):
    """A stick on a head as sampled toms show it [M]: a crack at 1 to 4 kHz and a little air at 4 to 12 kHz. Levels are
    peaks against a body normalised to 1; the t60s are how long each takes to fall 60 dB."""
    return burst(n, rng, 1000, 4000, crack_t60, crack_db) + burst(n, rng, 4000, 12000, air_t60, air_db)


# A phone plays almost nothing under 200 to 300 Hz. The phone-ready takes put the weight in overtones (2x, 3x, 4x ...),
# from which the ear rebuilds the missing low note, instead of in more bass.
def overtones(x, lo, hi, drive=6.0, bias=0.3):
    """A parallel layer of x's harmonics only: driven hard off-centre (so even harmonics appear too), kept to lo..hi Hz."""
    rest = np.tanh(bias * drive) / np.tanh(drive)             # what the shaper gives for silence: taken off, or the filter rings on a step
    return d.bp(d.saturate(x / (np.max(np.abs(x)) + 1e-12) + bias, drive) - rest, lo, hi)


# ================================================================ ding_text
@preset("ding_text", "Glockenspiel bar", "youtube", "accent", level=-22.0, heard="kept", use="Text or a caption popping up on screen")
def ding_text_glock_bar(rng):
    """One free bar at A6 (1760 Hz) with the bar ratios 1 : 2.756 : 5.404 : 8.933 [S], fitted to a recorded glockenspiel
    note (1769 Hz) [M], whose strike is a bright click (three quarters of the first 10 ms is above 4 kHz). The upper
    partials start 14, 8 and 24 dB under the fundamental (2.756x, 5.404x, 8.933x) and die faster than it, the 5.404x
    one fastest (time constants 100, 30 and 50 ms). The recording rings with a 310 ms time constant; here 160 ms, so it
    clears a voice. Nearly a pure tone with a bright tick. 4% of a tiny room."""
    n = secs(1.0)
    x = bar(1760.0, BAR, (1.0, 0.2, 0.4, 0.06), (0.16, 0.10, 0.03, 0.05), n) + burst(n, rng, 4000, 12000, 0.03, 0)
    return d.finish(d.reverb(d.fade(x, 0.0, 0.2), t60=0.25, mix=0.04, bright=0.7, pre_delay=0.004), tail_db=-50.0)


@preset("ding_text", "Bright ding", "youtube", "accent", level=-22.0, heard="kept", use="Text popping up on screen; rounder and lower")
def ding_text_bright(rng):
    """Fitted to the sfx-kit's `tone-ding-high` [M]: E6 (1320 Hz) with partials at 2.0x (-14.5 dB) and 2.75x (-26 dB),
    decaying with the kit's time constants of 150, 127 and 86 ms, opening with a bright 4 to 12 kHz tick, in 4% of a
    tiny room. Lower and rounder than the glockenspiel bar, with a clean octave above the note."""
    n = secs(0.9)
    x = bar(1320.0, (1.0, 2.0, 2.75, 3.5), (1.0, 0.19, 0.05, 0.02), (0.15, 0.127, 0.086, 0.05), n, attack=0.0002)
    x = x + burst(n, rng, 4000, 12000, 0.025, 5)
    return d.finish(d.reverb(d.fade(x, 0.0, 0.2), t60=0.25, mix=0.04, bright=0.7, pre_delay=0.004), tail_db=-50.0)


@preset("ding_text", "FM bell", "youtube", "accent", level=-22.0, heard="kept", use="Text popping up; glassy shimmer on the strike")
def ding_text_fm_bell(rng):
    """Chowning's 1973 FM bell idea [S]: the metal of the strike fades into a plain tone. Carrier 1320 Hz with the
    modulator at 2.76x [I], so every partial lies above the note and none implies a lower one; the index (3) dies with a
    35 ms time constant while the loudness dies with 150 ms, so the shimmer is only on the strike. 4% of a tiny room.
    Made at double rate so nothing folds back."""
    n = secs(0.9)
    tt = np.arange(n) / SR
    x = fm_os(1320.0, 2.76, 3.0 * np.exp(-tt / 0.035), n) * np.exp(-tt / 0.15)
    return d.finish(d.reverb(d.fade(x, 0.0005, 0.2), t60=0.25, mix=0.04, bright=0.7, pre_delay=0.004), tail_db=-50.0)


@preset("ding_text", "Front desk bell", "youtube", "accent", level=-22.0, heard="kept",
        use="Text popping up, or 'service, please!'; bright, long hum")
def ding_text_desk_bell(rng):
    """Fitted to a recorded front-desk bell [M]: a hum pair at 1326 and 1357 Hz (23 dB down at the strike, time constant
    446 ms) and two loud partials far above, at 3674 Hz (119 ms) and 6841 Hz (78 ms, with a weaker neighbour at 6811),
    about 1 : 2.74 : 5.1. Most of the strike is above 4 kHz. Those partials, levels and decays are used as measured, cut
    to about 1.2 s: a bright 'ting' that drops within a quarter second to a long quiet hum, a little rough from the
    31 Hz gap in the hum pair."""
    n = secs(1.3)
    x = np.zeros(n)
    for f, g, tau in ((1326.0, -24.0, 0.446), (1356.8, -22.5, 0.446), (3673.8, -4.0, 0.119), (6811.2, -11.0, 0.078), (6840.8, 0.0, 0.078)):
        x += bar(f, (1.0,), (d.db(g),), (tau,), n, attack=0.0003)
    x += burst(n, rng, 4000, 12000, 0.012, -6)
    return d.finish(d.reverb(d.fade(x, 0.0, 0.4), t60=0.3, mix=0.05, bright=0.7, pre_delay=0.004), fade_out=0.05, tail_db=-50.0)


@preset("ding_text", "Soft marimba note", "ui", "accent", level=-22.0, heard="kept", use="Text popping up under calm narration; soft, wooden")
def ding_text_marimba_soft(rng):
    """One marimba-like bar with the partials of the `notify` recipe's voice (1 : 3.93 : 9.2) at G6 (1568 Hz): a hard
    mallet (hardness 0.8), a short 2 to 8 kHz mallet click 4 dB down, the note ringing to -60 dB in 0.7 s, and 3% of a
    tiny room. The wooden, gentler ding."""
    n = secs(0.75)
    f = 1568.0
    x = d.modal([f, f * 3.93, f * 9.2], [0.7, 0.15, 0.05], [1.0, 0.5, 0.05], n, rng, hardness=0.8)
    x = d.hp(x, 300.0) + burst(n, rng, 2000, 8000, 0.012, -4)   # the struck start leaves a thump under 100 Hz; a ding has none
    return d.finish(d.reverb(x, t60=0.25, mix=0.03, bright=0.6, pre_delay=0.004), tail_db=-50.0)


@preset("ding_text", "Two notes rising", "youtube", "accent", level=-22.0, heard="kept", use="A list item or caption appearing; quick 'di-ding'")
def ding_text_two_note(rng):
    """Two glockenspiel bars (the free-bar ratios [S]), E6 then A6, 70 ms apart [I: inside the usual 60 to 80 ms], each
    with a 70 ms time constant, so the 'di-ding' is over in about 0.4 s. Dry, centred. The file starts on the first
    note."""
    n = secs(0.45)
    amps, taus = (1.0, 0.4, 0.15, 0.05), (0.07, 0.035, 0.018, 0.01)
    a = bar(1318.5, BAR, amps, taus, n) + burst(n, rng, 4000, 12000, 0.001, -25)
    b = bar(1760.0, BAR, amps, taus, n) + burst(n, rng, 4000, 12000, 0.001, -25)
    return d.finish(d.layer([(a, 0.0, -2.0), (b, 0.07, 0.0)]))


# ================================================================ dissonant_tom
@preset("dissonant_tom", "Tritone toms", "youtube", "accent", level=-20.0, heard="kept", use="Something is off or wrong; an uneasy reveal")
def dissonant_tom_tritone(rng):
    """Two 808-style toms a tritone apart, 130 and 184 Hz [I: mid and high tom pitches, because an interval at 90 Hz
    cannot be heard on a phone], the upper one 4 dB down and 10 ms late like a flam, both with a 65 ms time constant and
    driven (tanh 2.2) so the clash also lives at 260 to 550 Hz. No source describes this edit sound; every value is a
    guess."""
    n = secs(0.5)
    return d.finish(d.layer([(tom808(130.0, n, rng, tau=0.065, drive=2.2), 0.0, 0.0), (tom808(183.8, n, rng, tau=0.065, drive=2.2), 0.010, -4.0)]))


@preset("dissonant_tom", "Phone-ready tritone toms", "youtube", "accent", level=-20.0, heard="kept",
        use="Something is off; uneasy hit that carries on phones")
def dissonant_tom_phone_tritone(rng):
    """The tritone toms for small speakers, on higher drums: 150 and 212 Hz, the upper 3 dB down and 10 ms late. Each
    drum has the near-harmonic overtones measured from a sampled tom [M] (1.17, 1.41, 2.02, 2.41, 3.06x) with the 2.02x
    and 3.06x strong, so the two drums' 2nd and 3rd harmonics (303 against 428 Hz, 459 against 649 Hz) are tritones
    too, where a phone plays. Stick and air, dry."""
    n = secs(0.5)
    ratios, amps, taus = (1.0, 1.17, 1.41, 2.02, 2.41, 3.06), (1.0, 0.35, 0.3, 0.8, 0.3, 0.6), (0.09, 0.04, 0.035, 0.07, 0.04, 0.06)
    lo = drum(150.0, n, ratios, amps, taus, snap=0.0, settle=0.06)
    hi = np.concatenate([np.zeros(secs(0.010)), drum(212.1, n, ratios, amps, taus, snap=0.0, settle=0.06)])[:n] * d.db(-3)
    x = norm(lo + hi) + stick(n, rng, -4, -9, 0.04, 0.025)
    return d.finish(d.saturate(x * 0.6, 1.4))


# ================================================================ deep_bloop
@preset("deep_bloop", "Big bubble", "youtube", "accent", level=-22.0, heard="kept", use="Something bubbles or pops up; deep, swelling 'bwoop'")
def deep_bloop_bubble(rng):
    """Fitted to a recording of a large bubble [M], which is not the textbook bubble (a tone that decays from its start
    while rising slightly): it holds near 70 to 80 Hz for half its length while getting louder, then its pitch runs up
    to about 250 Hz and it stops within 40 ms, 0.4 s in all. Here the same shape in 0.29 s [I: shortened for an edit]:
    80 Hz rising to 250 Hz on a cubic curve, loudness growing to the end, a second harmonic 20 dB down. 'bwOOP': it
    swells and flicks up, then stops. Two octaves under the `pop` recipe; on a phone only the last third (above 200 Hz)
    is heard."""
    n = secs(0.29)
    u = np.linspace(0.0, 1.0, n)
    f = 80.0 * (250.0 / 80.0) ** (u ** 3)
    x = (d.sine(f) + 0.1 * d.sine(2.0 * f)) * (0.5 + 0.5 * u)
    return d.finish(d.fade(x, 0.008, 0.04), tail_db=None, fade_out=0.004)


@preset("deep_bloop", "Double bubble", "youtube", "accent", level=-22.0, heard="kept", use="Something bubbles up; two quick bloops")
def deep_bloop_double_bubble(rng):
    """Fitted to the sfx-kit's `pop-large-bubble` [M]: there a tone climbs 400 to 590 Hz in 80 ms and a second, smaller
    bubble starts at 82 ms and climbs on to 750 Hz. Here the same shape is 1.4 octaves lower and 1.4x slower [I]: a tone
    gliding 150 to 255 Hz over 260 ms, but fading with a 65 ms time constant, so mostly its first 150 ms are heard; the
    second bubble 115 ms in, gliding 245 to 300 Hz over 160 ms with a 40 ms time constant, 8 dB down. A soft contact
    click at the start as in the kit. 'Bl-oop'."""
    n1, n2 = secs(0.26), secs(0.16)
    a = d.fade(d.sine(d.glide(n1, 150.0, 255.0, 1.0)) * d.perc(n1, 0.002, T60 * 0.065), 0.0, 0.05)
    b = d.fade(d.sine(d.glide(n2, 245.0, 300.0, 1.0)) * d.perc(n2, 0.002, T60 * 0.04), 0.0, 0.03)
    x = d.layer([(a + burst(n1, rng, 200, 3000, 0.002, -22), 0.0, 0.0), (b, 0.115, -8.0)])
    return d.finish(d.saturate(x * 0.6, 1.3))


@preset("deep_bloop", "Sine drop", "youtube", "accent", level=-22.0, heard="kept", use="Something drops or sinks in; falling 'doop'")
def deep_bloop_sine_drop(rng):
    """A sine falling 350 to 110 Hz with a 40 ms time constant, 3 ms attack, loudness time constant 70 ms, low-passed at
    1.2 kHz [I], with light tanh drive so a phone gets a third harmonic. The falling kind of bloop, 'doop', with no click
    on the front: a hard attack would make it a kick drum."""
    n = secs(0.35)
    tt = np.arange(n) / SR
    x = d.sine(110.0 + 240.0 * np.exp(-tt / 0.04)) * d.perc(n, 0.003, T60 * 0.07)
    return d.finish(d.lp(d.saturate(x, 1.4), 1200))


@preset("deep_bloop", "Hollow FM bloop", "youtube", "accent", level=-22.0, heard="kept", use="A pop-up or blip; synthetic, hollow bloop")
def deep_bloop_fm(rng):
    """Two-operator FM with the modulator an octave below the carrier (150 and 75 Hz), index falling from 4 to 0 with a
    20 ms time constant (Chowning's wood-drum idea of a burst that collapses to a sine [S], with a harmonic ratio so it
    stays round), and the pitch flicking up 25% over the first 60 ms [I]. A synthetic 'bwop' with a hollow start."""
    n = secs(0.3)
    tt = np.arange(n) / SR
    x = d.fm(150.0 * (1.25 - 0.25 * np.exp(-tt / 0.03)), 0.5, 4.0 * np.exp(-tt / 0.02), n) * d.perc(n, 0.004, T60 * 0.055)
    return d.finish(d.lp(x, 2500))


@preset("deep_bloop", "Cartoon gulp", "cartoon", "accent", level=-22.0, heard="kept", use="A cartoon swallow, gulp or drip")
def deep_bloop_cartoon_gulp(rng):
    """A sine with a second harmonic falling 600 to 100 Hz over 220 ms [I] with a 28 Hz wobble of +-5% that makes it
    rubbery (without it, the sweep reads as a laser). 3 ms attack, 0.28 s, dry."""
    n = secs(0.28)
    tt = np.arange(n) / SR
    f = d.glide(n, 600.0, 100.0, 0.7) * (1.0 + 0.05 * np.sin(2 * np.pi * 28.0 * tt))
    x = (d.sine(f) + 0.2 * d.sine(2.0 * f)) * d.fade(d.bell_curve(n, 0.25, 0.3, 1.2), 0.003, 0.03)
    return d.finish(x)


# ================================================================ ominous_boom
def _boom808(rng, n):
    """A dry 808-style boom, mono, on the pitch curve measured from two sampled TR-808 bass drums [M]: a clean sub, a
    distorted copy kept to 90-500 Hz, a dull thump and the machine's small click on the hit."""
    tt = np.arange(n) / SR
    sub = d.sine(50.0 * (1.0 + 2.6 * np.exp(-tt / 0.006) + 0.15 * np.exp(-tt / 0.09))) * d.perc(n, 0.012, T60 * 0.4)
    grit = d.bp(d.saturate(sub, 6.0), 90, 500) * np.exp(-tt / 0.25)      # distortion on its own band keeps the sub clean
    thump = burst(n, rng, 40, 1000, 0.015, -8, "brown") + burst(n, rng, 1000, 4000, 0.03, -7)
    return d.fade(sub, 0.0, 0.3), d.fade(grit, 0.0, 0.3) + thump


@preset("ominous_boom", "Saturated 808 boom", "youtube", "accent", level=-18.0, heard="kept", use="Revealing something daunting; a big dark hit")
def ominous_boom_808_sat(rng):
    """Fitted to two sampled TR-808 bass drums at their long-decay setting [M]: 50 Hz; the pitch starts near 145 Hz and
    is down to 63 Hz by 20 ms and 53 Hz by 80 ms (a slower fall is a 'pew', not an 808); loudness peaks at 17 ms; time
    constant 550 ms; a click at 1 to 4 kHz 15 dB down for 10 ms; no harmonics at all. Here the measured pitch curve and
    attack, a 400 ms time constant [I: shorter, for an edit], and, unlike the machine, a heavily driven copy band-passed
    to 90-500 Hz with 18% of a 0.5 s dark room on it, for small speakers. About 2 s; the drop is a knock at the front,
    not a slide."""
    sub, top = _boom808(rng, secs(2.0))
    wet = d.reverb(top, t60=0.5, mix=0.18, bright=0.2, pre_delay=0.008)
    return d.finish(np.tanh(1.3 * d.layer([(sub, 0.0, 0.0), (wet, 0.0, -3.0)])), fade_out=0.15, tail_db=-50.0)


@preset("ominous_boom", "Vine-style boom", "youtube", "accent", level=-18.0, heard="kept", use="The meme boom on a dramatic reveal or stare")
def ominous_boom_vine_style(rng):
    """In the style of the 'vine boom', fitted to measurements of a copy of that sound [M]: no pitch sweep at all (a
    steady 49 Hz) and a few low partials ringing for a few hundred ms; no short crack but a wash of noise up to 10 kHz,
    12 dB down, fading over about 0.4 s; a flattened, distorted first 0.8 s; 3 s long with -20 dB at 1.6 s; 84% of the
    energy under 100 Hz. Built as: the 49 Hz body driven hard (tanh 3) for the flat top; partials at 37, 73, 91, 121,
    142 and 267 Hz, 3 to 15 dB under the body, with time constants of 100 to 400 ms; the noise wash; and 25% of a 1.5 s
    room. Long, roomy and boomy, as the original is."""
    n = secs(3.0)
    tt = np.arange(n) / SR
    sub = d.saturate(d.fade(np.sin(2 * np.pi * 49.1 * tt) * np.exp(-tt / 0.6), 0.002, 0.4) * 1.2, 3.0)   # driven: the flat top of the first 0.8 s
    parts = np.zeros(n)
    for f, g, tau in ((37.4, -8.0, 0.11), (73.2, -4.0, 0.14), (90.8, -12.0, 0.4), (121.0, -3.0, 0.1), (142.5, -15.0, 0.33), (267.3, -3.0, 0.17)):
        parts += d.db(g) * np.sin(2 * np.pi * (f * tt + rng.random())) * np.exp(-tt / tau)
    wash = d.hp(d.sweep(d.noise(n, rng, "pink"), "lp", d.glide(n, 9000.0, 700.0, 0.5), q=0.7), 250) * d.perc(n, 0.002, 1.1)
    x = sub + d.fade(parts, 0.002, 0.4) + wash / np.max(np.abs(wash)) * d.db(4)
    return d.finish(d.reverb(x, t60=1.5, mix=0.25, bright=0.3, pre_delay=0.01), fade_out=0.3, tail_db=-50.0)


@preset("ominous_boom", "Detuned double boom", "youtube", "accent", level=-18.0, heard="kept",
        use="Something ominous lands; a slow uneasy throb after")
def ominous_boom_detuned_double(rng):
    """Two dark sub hits a semitone apart, 46 Hz then 43.4 Hz 70 ms later [I], each on the fast pitch drop measured from
    sampled 808 bass drums [M], a soft 8 ms attack and a 450 ms time constant, so the pair throbs at 2.6 Hz as it dies.
    Each has a 2x layer at -10 dB; the sum is driven (tanh 2) and low-passed at 400 Hz [I], with a little dark room on
    the driven part. 'Bu-boom', then a slow uneasy throb for about 2 s. The darkest boom: on a phone only the drive's
    harmonics are left."""
    n = secs(2.2)
    tt = np.arange(n) / SR

    def hit(f):
        c = f * (1.0 + 2.6 * np.exp(-tt / 0.006) + 0.15 * np.exp(-tt / 0.09))   # the pitch curve measured from sampled 808 bass drums
        return d.fade(d.sine(c) * d.perc(n, 0.008, T60 * 0.45) + d.db(-10) * d.sine(2.0 * c) * d.perc(n, 0.008, T60 * 0.25), 0.0, 0.3)

    x = d.mono(d.layer([(hit(46.0), 0.0, 0.0), (hit(43.4), 0.07, -1.0)])) + d.pad_to(burst(n, rng, 40, 1000, 0.015, -14, "brown"), n + secs(0.07))
    drv = d.lp(d.saturate(x * 0.6, 2.0), 400, 4)
    return d.finish(d.reverb(drv, t60=0.6, mix=0.15, bright=0.1, pre_delay=0.01), fade_out=0.25)


@preset("ominous_boom", "Low piano cluster", "youtube", "accent", level=-18.0, heard="kept", use="A dark true-crime or horror reveal; piano hit")
def ominous_boom_piano_cluster(rng):
    """Five adjacent bottom piano notes struck together (A0 to C#1, 27.5 to 34.6 Hz): for each, 24 slightly stretched
    harmonics with a weak fundamental, as low piano strings have [I], a 4 ms felt-hammer onset and thump, low-passed at
    1.6 kHz, held as with the pedal down (each partial falls fast and then slowly, the whole with a 1.2 s time
    constant). Under it a clean 55 Hz sub (A1, in tune with the cluster) on the 808 bass drum's measured pitch curve [M],
    dry, and 15% of a 0.8 s dark room on the piano. About 2.2 s; the piano is what is heard first."""
    n = secs(2.2)
    tt = np.arange(n) / SR
    ks = np.arange(1, 25)
    x = np.zeros(n)
    for s in range(5):
        f = 27.5 * 2.0 ** (s / 12.0)
        amps = ks ** -0.8 * np.where(ks == 1, 0.15, np.where(ks == 2, 0.5, 1.0)) * rng.uniform(0.7, 1.0, len(ks))
        for k, a in zip(ks, amps):                            # phases are random: 120 partials starting together would be one spike
            fk = f * k * np.sqrt(1.0 + 0.0003 * k * k)
            r = (1.0 + 0.12 * k) / 0.43
            x += a * np.sin(2 * np.pi * (fk * tt + rng.random())) * (0.7 * np.exp(-tt * r) + 0.3 * np.exp(-tt * r / 4.0))
    x = d.lp(d.fade(x, 0.004, 0.4) * np.exp(-tt / 1.2), 1600, 2)
    x = norm(x) + burst(n, rng, 50, 500, 0.02, -6, "brown")
    x = d.saturate(x * 0.6, 1.6)
    sub = d.fade(d.sine(55.0 * (1.0 + 2.6 * np.exp(-tt / 0.006) + 0.15 * np.exp(-tt / 0.09))) * d.perc(n, 0.01, T60 * 0.5), 0.0, 0.4)
    wet = d.reverb(x, t60=0.8, mix=0.15, bright=0.2, pre_delay=0.01)
    return d.finish(d.layer([(sub, 0.0, -2.0), (wet, 0.0, 0.0)]), fade_out=0.3)


@preset("ominous_boom", "Reverse suck, then boom", "youtube", "accent", level=-18.0, heard="kept", use="A build into a reveal, boom on the hit")
def ominous_boom_suck_in(rng):
    """The saturated 808 boom with its own reverb played backwards in front of it: 0.5 s of the boom's 1.5 s room,
    reversed and high-passed at 120 Hz so it pulls in without adding weight, plus a quiet band of noise that rises in
    level and pitch (300 to 2200 Hz), both cut 15 ms before the hit [I]: 'shhhwp-BOOM'. The gap before the hit is what
    makes it punch. The sync point is the hit, 0.5 s in."""
    lead = 0.5
    sub, top = _boom808(rng, secs(1.3))
    boom = np.tanh(1.3 * d.layer([(sub, 0.0, 0.0), (d.reverb(top, t60=0.5, mix=0.18, bright=0.2, pre_delay=0.008), 0.0, -3.0)]))
    wet = d.reverb(sub + top, t60=1.5, mix=1.0, bright=0.5, pre_delay=0.0)[secs(0.03):secs(0.03) + secs(lead - 0.015)]
    suck = d.fade(d.hp(d.reverse(wet), 120), 0.3, 0.004)
    k = len(suck)
    air = d.fade(d.sweep(d.noise(k, rng, "pink"), "bp", d.glide(k, 300.0, 2200.0), q=1.2) * d.line(k, 0.0, 1.0, 3.0), 0.0, 0.004)
    peak = np.max(np.abs(boom))
    parts = [(suck / np.max(np.abs(suck)) * peak, 0.0, -9.0), (air / np.max(np.abs(air)) * peak, 0.0, -16.0), (boom, lead, 0.0)]
    return d.finish(d.layer(parts), fade_in=0.01, fade_out=0.08), {"hit": lead}


@preset("ominous_boom", "Phone-ready gritty boom", "youtube", "accent", level=-18.0, heard="kept", use="An ominous reveal that must carry on phones")
def ominous_boom_phone_mid(rng):
    """For small speakers: the weight is in a distorted mid layer, not the sub. The 808 boom's pitch fall (118 to 48 Hz,
    50 ms) drives a hard off-centre distortion kept to 200-800 Hz, so harmonics 4 to 16 of the falling note carry the
    drop and the ear supplies the 48 Hz under them; the clean sub is 12 dB under that layer. A 40 ms driven noise burst
    (600 Hz to 5 kHz) marks the hit; 15% of a 0.5 s dark room on the mid [I]. A boom with a falling growl."""
    n = secs(1.3)
    tt = np.arange(n) / SR
    c = 48.0 + 70.0 * np.exp(-tt / 0.05)
    sub = d.fade(d.sine(c) * d.perc(n, 0.004, T60 * 0.28), 0.0, 0.15)
    mid = d.fade(overtones(d.sine(c) + 0.5 * d.sine(2.0 * c), 200, 800, drive=8.0) * d.perc(n, 0.003, T60 * 0.22), 0.0, 0.15)
    grit = d.saturate(burst(n, rng, 600, 5000, 0.04, 0), 3.0)
    top = d.reverb(mid / np.max(np.abs(mid)) + d.db(-7) * grit, t60=0.5, mix=0.15, bright=0.3, pre_delay=0.008)
    return d.finish(np.tanh(1.2 * d.layer([(sub, 0.0, -12.0), (top, 0.0, 0.0)])), fade_out=0.08)


# ================================================================ sonar_ping
@preset("sonar_ping", "Held sonar pulse", "realistic", "signal", level=-21.0, heard="kept", use="A submarine's sonar in a realistic scene; held tone")
def sonar_ping_active_real(rng):
    """An active sonar pulse: a constant tone at 1.0 kHz, the bottom of a hull sonar's 1 to 5 kHz range [S], lasting
    0.3 s (published pulses run tens to hundreds of ms [S]) with 15 ms edges, in the sea's reverberation made dark (a
    3 s room whose highs die first, 35% wet). No echo comes back. A held tone with square-ish ends rather than a struck,
    decaying ping."""
    pulse = d.fade(d.sine(1000.0, secs(0.3)), 0.015, 0.015)
    return d.finish(d.reverb(pulse, t60=3.0, mix=0.35, bright=0.2, pre_delay=0.03), fade_out=0.4, tail_db=-50.0)


# The ping the takes below share: 700 Hz with a little second harmonic, a 4 ms attack, a 150 ms time constant and a 1%
# sag, in 30% of a 3 s dark room with 40 ms pre-delay [I].
def dark_ping():
    return ping(700.0, secs(1.0), 0.15, fall=0.01)


def dark_room(x, seed=0):
    return d.reverb(x, t60=3.0, mix=0.3, bright=0.15, pre_delay=0.04, seed=seed)


@preset("sonar_ping", "Lone ping, long tail", "cinematic", "signal", level=-20.0, heard="kept",
        use="A single sonar ping under a deep-sea scene; long tail")
def sonar_ping_long_tail(rng):
    """One ping (700 Hz with a little second harmonic, 4 ms attack, 150 ms time constant, a 1% sag) in 30% of a 3 s dark
    room with 40 ms pre-delay [I]. Nothing comes back, so the room rings out on its own, about 3.5 s.
    `sonar_ping_single` is the same ping ended at 1.5 s."""
    return d.finish(dark_room(dark_ping()), fade_out=0.5, tail_db=-55.0)


@preset("sonar_ping", "Lone ping, short", "cinematic", "signal", level=-20.0, heard="kept", use="One sonar ping on a cut or reveal; short")
def sonar_ping_single(rng):
    """The same ping and room as `sonar_ping_long_tail`, ended cleanly for an edit: the room fades out over 0.4 s from
    1.1 s in, so the file is 1.5 s."""
    return d.finish(d.fade(dark_room(dark_ping())[:secs(1.5)], 0.0, 0.4), tail_db=None)


# A film submarine's active sonar pings every several seconds with the ring heard out in between: 4 to 6 s [I]; a
# film-style sonar recording repeats every 6.24 s [M]. The ping's room is down 55 dB by about 2.5 s, so 5 s apart lets
# each ring die away before the next ping; closer pings land in the last one's ring and sound too close for a film.
PING_GAP = 5.0


@preset("sonar_ping", "Two pings, five seconds apart", "cinematic", "signal", level=-20.0, heard="kept",
        use="Submarine sonar in a film: ping, ring, ping")
def sonar_ping_pair(rng):
    """The ping sent twice, 5.0 s apart (see `PING_GAP`), the second 2 dB down [I], both in the one dark 3 s room so they
    are in the same water. Marks on both pings. About 7 s: each ring is heard for about 2.5 s, then the water is quiet
    until the next."""
    p = dark_ping()
    return (d.finish(dark_room(d.layer([(p, 0.0, 0.0), (p, PING_GAP, -2.0)])), fade_out=0.5, tail_db=-55.0),
            {"first": 0.0, "second": PING_GAP})


@preset("sonar_ping", "Pings closing in", "cinematic", "signal", level=-20.0, heard="kept",
        use="A hunter closing in on a submarine; tension rising")
def sonar_ping_closing_in(rng):
    """The ping five times in the one dark 3 s room, the gaps shrinking 4.0, 3.0, 2.2 and 1.6 s and each ping 1 dB louder
    than the one before [I]. A real active sonar waits for the echo before it pings again, so the gap follows the range
    being searched (sound crosses about 1.5 km of sea water a second: a 1.6 s gap is a search out to about 1.2 km); a
    hunter closing in shortens its range and pings faster, which films use for rising tension [I]. Marks on every ping.
    About 13 s."""
    p = dark_ping()
    starts = np.concatenate([[0.0], np.cumsum([4.0, 3.0, 2.2, 1.6])])
    x = dark_room(d.layer([(p, float(s), -4.0 + i) for i, s in enumerate(starts)]))
    return d.finish(x, fade_out=0.5, tail_db=-55.0), {f"ping{i + 1}": float(s) for i, s in enumerate(starts)}


@preset("sonar_ping", "Steady ping loop", "cinematic", "bed", level=-24.0, heard="kept", loops=True,
        use="Under a submarine or deep-sea scene, pinging steadily")
def sonar_ping_steady_loop(rng):
    """A 20 s seamless loop of the ping, one every 5.0 s (as in `sonar_ping_pair`), each ringing out for about 2.5 s, then
    near silence until the next. Each ping goes through its own seed of the same dark 3 s room and the four are at 0, -2,
    -0.5 and -2.5 dB [I], so the passes are not copies; anything that rings past the end is folded back onto the
    start."""
    p = dark_ping()
    parts = [(dark_room(p, seed=i), PING_GAP * i, g) for i, g in enumerate((0.0, -2.0, -0.5, -2.5))]
    return d.finish(wrap(d.layer(parts), secs(4 * PING_GAP)), tail_db=None, fade_in=0, fade_out=0, dc=False)
