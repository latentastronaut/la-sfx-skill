"""System and texting sounds: a Windows-style chime and alert, phone and messenger alerts, typing on keypads and
screens, the sound of a message sent, and message swooshes.

Each is an original take in the style of a well-known desktop or phone sound; none copies or analyses a recording of
the sound it is styled on. In the notes on how each is made, [S] marks a fact a published source states, [T] a pitch
read from a published guitar-tab transcription (standard tuning assumed, so intervals are firmer than absolute pitch)
and [I] a guess.
"""
import numpy as np
from scipy import signal

import sfx_dsp as d
import sfx_recipes as R
from sfx_dsp import SR, secs
from sfx_presets import preset, sound

sound("system_chimes", "Windows-style chimes and alert")
sound("text_typing", "Texting: typing")
sound("text_received", "Texting: received")
sound("text_sent", "Texting: sent")
sound("message_swoosh", "Message swoosh")

# Note frequencies rounded to 0.01 Hz, as these takes were kept (not sfx_notes.hz, which differs in the last digits).
N = {"C4": 261.63, "C#4": 277.18, "D4": 293.66, "F#4": 369.99, "G4": 392.0, "B4": 493.88, "C5": 523.25, "D5": 587.33,
     "G5": 783.99, "D6": 1174.66, "G6": 1567.98}


# ---------------------------------------------------------------- helpers
def marimba(f, tau, rng, hard=0.55, knock_db=-15.0):
    """A marimba bar: partials near 1 : 4 : 10 whose upper two die fast, plus the mallet's short knock. tau in seconds."""
    n = secs(tau * 7.5 + 0.03)
    bar = d.modal([f, f * 3.93, f * 9.2], [6.9 * tau, 2.0 * tau, 0.8 * tau], [1.0, 0.25, 0.05], n, rng, hardness=hard)
    k = secs(0.012)
    knock = d.bp(d.noise(k, rng), 300, 2000) * d.perc(k, 0.0003, 0.008)   # a recorded bar's knock sits below and around its note
    bar[:k] += knock * d.db(knock_db) * 3.0
    return bar


def epiano(f, seconds, t60, bright=1.0):
    """FM electric piano: a 1:1 pair whose index falls (bark, then mellow) and a 1:14 'tine' that lasts 80 ms."""
    n = secs(seconds)
    tt = np.arange(n) / SR
    body = d.fm(f, 1.0, 0.15 + 1.3 * bright * np.exp(-tt / (t60 / 5.0)), n)
    tine = d.fm(f, 14.0, 0.6 * bright * np.exp(-tt / 0.04), n) * np.exp(-tt / 0.08)
    return (body + 0.25 * tine) * d.perc(n, 0.002, t60)


def crush(x, rate=22050, bits=8):
    """An old sound file: band-limited to half of `rate`, held between its samples, and rounded to 2**bits levels."""
    y = d.lp(x, rate * 0.45, 6)
    step = SR / rate
    y = y[(np.floor(np.arange(len(y)) / step) * step).astype(int)]
    peak = np.max(np.abs(y)) + 1e-12
    q = 2.0 ** (bits - 1)
    return d.lp(np.round(y / peak * q) / q * peak, rate * 0.5, 4)


def beep(freqs, seconds, ramp=0.003, amps=None):
    """A hard-gated buzzer tone: steady sines switched on and off with ramps just long enough not to click."""
    n = secs(seconds)
    amps = amps or [1.0] * len(freqs)
    return d.fade(sum(a * d.sine(f, n) for f, a in zip(freqs, amps)) / sum(amps), ramp, ramp)


def vowel(src, f1, f2, f3=2400.0):
    """Mouth resonances on a buzzy source: three moving band-pass peaks (formants). f1..f3 are curves or numbers."""
    return (d.sweep(src, "bp", f1, q=7.0) + 0.6 * d.sweep(src, "bp", f2, q=9.0) + 0.2 * d.sweep(src, "bp", f3, q=10.0))


def typed(rng, key, gaps):
    """A run of key sounds: key(rng, i) makes each one fresh, so no two are the same sample; +-1 dB each."""
    parts, t = [], 0.0
    for i, g in enumerate(gaps):
        parts.append((key(rng, i), t, float(rng.uniform(-1.0, 1.0))))
        t += float(g)
    return d.layer(parts)


def gaps_for(rng, count, lo=0.08, hi=0.2, word_every=5, word_gap=0.32):
    """Uneven gaps between key presses, with a longer one now and then where a word would end."""
    g = rng.uniform(lo, hi, count)
    g[word_every - 1::word_every] += word_gap - hi
    return g


def notes(seq, voice, gain_last=0.0):
    """seq is [(note name or Hz, start seconds)]; voice(f) makes one note. Every note but the last is 1.5 dB down."""
    parts = []
    for i, (p, at) in enumerate(seq):
        parts.append((voice(N[p] if isinstance(p, str) else p), at, gain_last if i == len(seq) - 1 else -1.5))
    return d.layer(parts)


def chip_out(x):
    """An early console's output stage: a 90 Hz first-order high-pass takes away a one-sided pulse's offset (which an 18 Hz
    clean-up filter turns into a slow thump after every blip), and a gentle 14 kHz top. Not sfx_chip's stage (37 Hz after
    its own voices): these blips are plain pulses, kept as they sound through this one."""
    x = signal.lfilter(*signal.butter(1, 90.0, "highpass", fs=SR), x)
    return signal.lfilter(*signal.butter(1, 14000.0, fs=SR), x)


def clean_ding(f, seconds, t60, rng):
    """A struck ding that is nearly a pure tone: partials at 2.0x and 2.75x sit 14 and 24 dB under the note (about the levels
    measured on the sfx-kit's recorded ding), with no FM sidebands, whose clangy overtones spread past 10 kHz."""
    return d.modal([f, f * 2.0, f * 2.75], [t60, t60 * 0.7, t60 * 0.45], [1.0, 0.2, 0.06], secs(seconds), rng, hardness=0.7)


def _aim_voice(rng):
    def v(f):
        return d.modal([f, f * 2, f * 3], [0.45, 0.3, 0.2], [1.0, 0.45, 0.25], secs(0.5), rng, hardness=0.7)
    return v


def _air(rng, n, f, q, env):
    flutter = 1.0 + d.lp(rng.standard_normal(n), 25, 2)        # real air is never perfectly smooth
    # a recorded swish has almost nothing under 250 Hz; a single band-pass on pink noise leaves a lot there
    return d.hp(d.sweep(d.noise(n, rng, "pink"), "bp", f, q=q), 300, 4) * env * flutter


# ================================================================ system_chimes
@preset("system_chimes", "Four chimes falling", "retro-tech", "jingle", level=-22.0, heard="kept",
        use="A friendly system notice or something arriving; old-PC flavour")
def system_chimes_descending(rng):
    """In the style of the Windows 'chimes': four notes falling G5 D5 C5 G4 [T], 100 ms apart [I], on tubular-bell
    partials (1, 2, 3.01, 4.18, 5.43) [I], reduced to a 22 kHz 8-bit file as sounds of that era often were [I]; about
    0.85 s. Each bell rings about half a second with quiet upper partials and a soft strike, so the four notes stay
    countable instead of piling into one clangy chord over the 8-bit hiss."""
    def v(f):
        return d.modal([f, f * 2, f * 3.01, f * 4.18, f * 5.43], [0.55, 0.35, 0.25, 0.18, 0.12], [1.0, 0.4, 0.22, 0.08, 0.04],
                       secs(0.9), rng, hardness=0.7)
    x = d.mono(notes([("G5", 0.0), ("D5", 0.1), ("C5", 0.2), ("G4", 0.3)], v))
    return d.finish(crush(x, 22050, 8), fade_out=0.05, tail_db=-45.0)


@preset("system_chimes", "Soft two-note rise", "ui", "signal", level=-22.0, heard="kept", use="A calm system alert or notification pop-up")
def system_chimes_win11_two_note(rng):
    """In the style of the calm Windows 11 alerts: two soft notes a fifth apart, 523 then 784 Hz [I], 240 ms apart, each a
    sine with a little second and third harmonic and a 10 ms attack, so neither note clicks; a light room with a 0.5 s
    decay; 1.3 s long, the length reported for the Windows 11 'background' sound, which is a two-note figure [S]."""
    def v(f):
        n = secs(0.9)
        return (d.sine(f, n) + 0.18 * d.sine(f * 2, n) + 0.05 * d.sine(f * 3, n)) * d.perc(n, 0.01, 0.8)
    x = notes([(523.25, 0.0), (783.99, 0.24)], v)
    return d.finish(d.reverb(x, t60=0.5, mix=0.2, bright=0.4, seed=11)[:secs(1.3)], fade_out=0.25, tail_db=None)


# ================================================================ text_typing
@preset("text_typing", "Phone keyboard ticks", "ui", "feedback", level=-26.0, heard="kept", use="Typing a text message on a phone screen")
def text_typing_iphone_ticks(rng):
    """In the style of the iPhone keyboard click (documented only as a system sound, no numbers [S]). Each key: an 8 ms
    burst of noise band-passed around 2.1 kHz and kept under 5 kHz, plus a 700 Hz sine with a 7 ms decay, 25 ms in all,
    centre moved +-8% and level +-1 dB per key [I recipe]. Twelve keys at uneven gaps. The burst's 0.8 ms attack and its
    cut top take the edge off (a sharper onset sprays a tick up to 20 kHz on every key): still a 'tick', not a 'tok'."""
    def key(rng, i):
        n = secs(0.025)
        c = 2100.0 * rng.uniform(0.92, 1.08)
        burst = d.lp(d.bp(d.noise(n, rng), c / 1.28, c * 1.28), 5000, 2) * d.perc(n, 0.0008, 0.012)
        body = d.sine(700.0 * rng.uniform(0.95, 1.05), n) * np.exp(-np.arange(n) / (0.007 * SR))
        return d.fade(burst * 2.0 + body * 0.35, 0.0008, 0.004)
    return d.finish(typed(rng, key, gaps_for(rng, 12, 0.09, 0.2)), fade_out=0.004)


@preset("text_typing", "Keypad touch-tones", "retro-tech", "feedback", level=-24.0, heard="kept", use="Dialling or texting on an old mobile phone")
def text_typing_nokia_dtmf(rng):
    """A phone keypad with touch-tones on. Each key is its two real DTMF tones (low group 697/770/852/941 Hz, high group
    1209/1336/1477 Hz) for 0.1 s, the fixed 'short' length in the Nokia 3310 manual [S]; which keys are pressed is
    arbitrary. Nine keys, a longer gap after every fourth. It sounds like dialling more than texting, which is what key
    tones on those phones were. The `phone` recipe also makes keypad digits."""
    low, high = (697.0, 770.0, 852.0, 941.0), (1209.0, 1336.0, 1477.0)

    def key(rng, i):
        return beep([low[int(rng.integers(4))], high[int(rng.integers(3))]], 0.1, 0.003)
    return d.finish(typed(rng, key, gaps_for(rng, 9, 0.16, 0.3, word_every=4, word_gap=0.5)), fade_out=0.003)


@preset("text_typing", "Soft wooden tock keys", "ui", "feedback", level=-26.0, heard="kept", use="Typing on a phone screen; softer and rounder")
def text_typing_android_tock(rng):
    """In the style of an Android keyboard's soft key sound; no source was found for it, so this is a guess [I]: a small
    wooden 'tock', two short partials at 800 and 2200 Hz over a quiet, steady 400 Hz body that is gone in 20 ms, 30 ms per
    key. The 800 Hz wood leads; a low body sliding down in pitch would make every key a weak dry tom. Rounder and lower
    than the phone ticks."""
    def key(rng, i):
        n = secs(0.035)
        s = rng.uniform(0.93, 1.07)
        wood = d.modal([800.0 * s, 2200.0 * s], [0.03, 0.015], [1.0, 0.35], n, rng, hardness=0.5)
        body = d.sine(400.0 * s, n) * np.exp(-np.arange(n) / (0.005 * SR))
        return d.fade(wood + 0.35 * body, 0.0003, 0.005)
    return d.finish(typed(rng, key, gaps_for(rng, 12, 0.09, 0.2)), fade_out=0.005)


@preset("text_typing", "8-bit typing blips", "8-bit", "feedback", level=-25.0, heard="kept", use="Text appearing letter by letter in a retro game")
def text_typing_8bit_blips(rng):
    """Typing as a game console would do it: one blip per key on one of three stepped pitches (B4, D5 and the tritone
    under D5), a 25% pulse that is one-sided like the chip's, two 60 Hz frames long with the second at half volume,
    through the console's 90 Hz output high-pass [I]. Fourteen keys, a longer gap after every sixth: text appearing
    letter by letter. The pulse is drawn here rather than with sfx_chip's voices, as it was kept."""
    pitches = (N["B4"], N["D5"], N["D5"] / 2 ** 0.5)
    frame = secs(1.0 / 60.0)

    def key(rng, i):
        vol = np.repeat([1.0, 0.5], frame)
        return (d.square(pitches[int(rng.integers(3))], 2 * frame, width=0.25) * 0.5 + 0.5) * vol * 0.5
    x = typed(rng, key, gaps_for(rng, 14, 0.07, 0.13, word_every=6, word_gap=0.25))
    return d.finish(chip_out(d.mono(x)), fade_out=0.002)


# ================================================================ text_received
@preset("text_received", "Marimba three notes up", "ui", "signal", level=-22.0, heard="kept", use="A text message arrives on a phone; three wooden notes")
def text_received_iphone_marimba(rng):
    """In the style of the iPhone Tri-tone: marimba, scale degrees 1-5-8 rising at even eighth-note spacing [S, from its
    maker's write-up]. The pitches G5 D6 G6, the 115 ms spacing and the 0.9 s length are guesses [I]; bar partials 1,
    3.93, 9.2 with a mallet knock, the bar decay checked against the sfx-kit's recorded marimba notes."""
    x = d.layer([(marimba(N["G5"], 0.10, rng), 0.0, -1), (marimba(N["D6"], 0.085, rng), 0.115, -1), (marimba(N["G6"], 0.09, rng), 0.23, 0)])
    return d.finish(d.reverb(x, t60=0.3, mix=0.05, bright=0.6, seed=19), fade_out=0.05, tail_db=-50.0)


@preset("text_received", "AIM-style falling bells", "retro-tech", "signal", level=-22.0, heard="kept",
        use="Message arrives in an old desktop chat app; falling bells")
def text_received_aim_falling(rng):
    """In the style of the AIM 'message received' sound: three notes falling in perfect fourths, B4 F#4 C#4 [T], 100 ms
    apart [I], on a soft bell with partials 1, 2, 3 [I recipe], reduced to a 22 kHz 8-bit file [I]. Its mirror image is
    `text_sent_aim_rising`."""
    x = d.mono(notes([("B4", 0.0), ("F#4", 0.1), ("C#4", 0.2)], _aim_voice(rng)))
    return d.finish(crush(x, 22050, 8), fade_out=0.04, tail_db=-45.0)


@preset("text_received", "ICQ-style 'uh-oh'", "cartoon", "signal", level=-21.0, heard="kept", use="A message arrives in a retro chat app; comic 'uh-oh'")
def text_received_icq_uh_oh(rng):
    """In the style of the ICQ 'uh-oh', which is a voice-like two-syllable fall, not a tone; no pitches are documented [S].
    A buzzy source through three moving mouth resonances: 'uh' (640, 1190 Hz) on G4 for 110 ms, a 60 ms stop, then 'oh'
    (570 to 450 and 880 to 800 Hz) gliding from just above D4 to just under C4 [I throughout]. A stylised instrument, not
    a voice."""
    def syll(f0, f1, f2, seconds, t60):
        n = secs(seconds)
        f = f0 * (1.0 + 0.01 * d.lp(rng.standard_normal(n), 30, 1) * 6.0)
        src = d.lp(d.saw(f), 2500, 1) + 0.04 * d.noise(n, rng)
        return d.fade(vowel(src, f1, f2) * d.perc(n, 0.012, t60), 0.004, 0.03)
    n2 = secs(0.26)
    uh = syll(np.full(secs(0.11), N["G4"]), 640.0, 1190.0, 0.11, 0.5)
    oh = syll(d.glide(n2, N["D4"] * 1.03, N["C4"] * 0.97), d.line(n2, 570.0, 450.0), d.line(n2, 880.0, 800.0), 0.26, 0.6)
    return d.finish(d.layer([(uh, 0.0, 0), (oh, 0.17, 0)]), fade_out=0.03)


@preset("text_received", "Pop then ding", "ui", "signal", level=-22.0, heard="kept", use="A chat message pops up on a phone; pop then ding")
def text_received_messenger_pop_ding(rng):
    """In the style of Facebook Messenger on a phone, described as a high 'pop-ding' [S]: a sine blip dropping 900 to
    500 Hz in 40 ms, then a small struck ding at 1760 Hz, 3 dB under it, that is nearly a pure tone (overtones at 2.0x and
    2.75x, 14 and 24 dB down) [I recipe], in a trace of room. The desktop version is described as a lower 'pop-om' [S]:
    pitch this an octave down for that."""
    n = secs(0.045)
    pop = d.sine(d.glide(n, 900.0, 500.0), n) * d.perc(n, 0.002, 0.06)
    ding = clean_ding(1760.0, 0.5, 0.45, rng)
    x = d.layer([(d.fade(pop, 0, 0.005), 0.0, 0), (ding, 0.05, -3)])
    return d.finish(d.reverb(x, t60=0.3, mix=0.06, bright=0.7, seed=27), fade_out=0.06, tail_db=-50.0)


# ================================================================ text_sent
# A frequent action gets a smaller, quieter sound than an alert [S, Google's sound guidance], so every 'sent' take is
# quicker and lower than the alerts above.
@preset("text_sent", "AIM-style rising bells", "retro-tech", "feedback", level=-23.0, heard="kept", use="A message sent in an old desktop chat app")
def text_sent_aim_rising(rng):
    """In the style of the AIM 'message sent' sound: C#4 F#4 B4, rising perfect fourths, the mirror of 'received' [T]. The
    bell and the 8-bit file of `text_received_aim_falling`, with the notes 70 ms apart instead of 100 [I] and 1 dB
    quieter."""
    x = d.mono(notes([("C#4", 0.0), ("F#4", 0.07), ("B4", 0.14)], _aim_voice(rng)))
    return d.finish(crush(x, 22050, 8), fade_out=0.04, tail_db=-45.0)


@preset("text_sent", "Soft pop up", "ui", "feedback", level=-23.0, heard="kept", use="A chat message sent; tiny and round")
def text_sent_pop_up(rng):
    """The 'sent' pop of chat apps in general (no source for any one app's): a sine flicking 600 to 1000 Hz in 25 ms with
    a 70 ms decay and a 3 ms click [I recipe]; about a tenth of a second. Close to the `pop` recipe, which is the same idea
    with a wider flick."""
    n = secs(0.1)
    f = np.concatenate([d.glide(secs(0.025), 600.0, 1000.0), np.full(n - secs(0.025), 1000.0)])
    x = d.sine(f) * d.perc(n, 0.002, 0.16)
    k = secs(0.003)
    x[:k] += d.bp(d.noise(k, rng), 1500, 5000) * d.perc(k, 0.0002, 0.003) * 0.6
    return d.finish(x, fade_out=0.01)


@preset("text_sent", "Nokia-style double beep", "retro-tech", "feedback", level=-23.0, heard="kept", use="A text sent on an old mobile phone")
def text_sent_nokia_double_beep(rng):
    """In the style of an old Nokia confirming a sent message. No source was found for that tone, so this is a guess in the
    language of the keypad tones: two hard-gated beeps, 70 then 90 ms, the second a fourth higher (1.5 then 2 kHz), each
    with its third harmonic as from a small buzzer [I]. 'Bi-beep', rising."""
    a = beep([1500.0, 4500.0], 0.07, 0.002, [1.0, 0.25])
    b = beep([2000.0, 6000.0], 0.09, 0.002, [1.0, 0.25])
    return d.finish(d.layer([(a, 0.0, 0), (b, 0.1, 0)]), fade_out=0.002)


@preset("text_sent", "Marimba two-note flick", "ui", "feedback", level=-24.0, heard="kept", use="A text message sent from a phone; two wooden notes")
def text_sent_marimba_flick(rng):
    """A 'sent' partner for `text_received_iphone_marimba`, not styled on a documented sound: the same bars, the fifth as a
    45 ms grace note into the octave (D6 into G6), so it is the tail end of the received figure [I]."""
    x = d.layer([(marimba(N["D6"], 0.05, rng), 0.0, -4), (marimba(N["G6"], 0.085, rng), 0.045, 0)])
    return d.finish(d.reverb(x, t60=0.3, mix=0.05, bright=0.6, seed=31), fade_out=0.04, tail_db=-50.0)


@preset("text_sent", "Octave e-piano flam", "ui", "feedback", level=-23.0, heard="kept", use="A message sent or an action confirmed; soft e-piano")
def text_sent_android_octave_flam(rng):
    """In the style of Google's own interface sounds, whose signature is two piano notes an octave apart in G, struck nearly
    together ('flamming') [S]. Here G4 and G5 on an FM electric piano 35 ms apart, low first, half a second long
    [I: register, spacing, instrument, and using it for 'sent']."""
    x = d.layer([(epiano(N["G4"], 0.5, 0.45, 0.8), 0.0, -2), (epiano(N["G5"], 0.5, 0.45, 0.8), 0.035, 0)])
    return d.finish(d.reverb(x, t60=0.35, mix=0.08, seed=33), fade_out=0.06, tail_db=-50.0)


# ================================================================ message_swoosh
@preset("message_swoosh", "Short dry swish", "youtube", "transition", level=-21.0, heard="kept",
        use="A text bubble popping in during an edit; shortest, driest")
def message_swoosh_youtube_dry(rng):
    """A swoosh for a text bubble in a commentary edit: 150 ms, mono, no room, one band of pink noise sweeping 700 to
    2200 Hz with a resonance high enough to cut through a voice, nothing under 300 Hz [I]. Short enough to sit on a single
    cut; works for send or receive. The mark is the loudest point."""
    n = secs(0.15)
    env = d.bell_curve(n, 0.45, 0.2, 1.3) ** 1.3
    x = _air(rng, n, d.glide(n, 700.0, 2200.0), 2.5, env)
    return d.finish(x, fade_in=0.004, fade_out=0.02), {"peak": 0.45 * 0.15}


@preset("message_swoosh", "Tonal bubble swoop", "ui", "transition", level=-23.0, heard="kept", use="A message bubble sliding in; a tone, no air")
def message_swoosh_tonal_swoop(rng):
    """A swoosh with no air in it, for apps whose sounds are all tones: three sines a fifth and an octave apart gliding up
    an octave in 180 ms (330 to 660 Hz at the bottom) with a soft start and a quick fade, in a small room [I]. More 'bloop'
    than 'whoosh', and it cannot turn to hiss on a phone speaker as noise swooshes can. Reverse it for a receive."""
    n = secs(0.2)
    f = d.glide(n, 330.0, 660.0, 0.7)
    x = (d.sine(f) + 0.4 * d.sine(f * 1.5) + 0.25 * d.sine(f * 2)) * d.bell_curve(n, 0.4, 0.22, 1.3)
    return d.finish(d.reverb(x, t60=0.25, mix=0.08, seed=37), fade_in=0.005, fade_out=0.04, tail_db=-50.0)


@preset("message_swoosh", "Short air whoosh", "ui", "transition", level=-23.0, heard="kept",
        use="A message sent or flying across the screen; airy")
def message_swoosh_short_air(rng):
    """The `whoosh` recipe with seconds=0.25, lo=400, hi=2200, body=0.2, sharp=0.15, peak=0.4 and travel=1: airy, a quarter
    of a second, moving across. It is the recipe's own sound, so a change to the recipe changes this preset too. The marks
    are the recipe's."""
    x, _, marks = R.render("whoosh", seed=int(rng.integers(1 << 30)), seconds=0.25, lo=400.0, hi=2200.0, body=0.2, sharp=0.15, peak=0.4, travel=1.0)
    return x, marks
