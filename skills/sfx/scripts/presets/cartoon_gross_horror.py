"""Cartoon, gross and horror: farts and a splat; the classic cartoon kit (slide whistles, jaw-harp and spring boings,
temple blocks, tiptoe runs, the sad trombone, timpani, flexatone, vibraslap, birdies); a waterphone and a broken music
box; a theremin, ghost moans, a singing saw, and two haunted beds that loop.

In the notes on how each is made, [S] marks a value a published source states (the Minnaert bubble pitch, the
xylophone and free-bar partial ratios, the Peterson and Barney vowel formants, the theremin's tone), [M] one measured
from a reference recording (used as a reference only, no samples taken), [K] a textbook or remembered value not
checked here, and [I] a guess.
"""
import numpy as np
from scipy import signal

import sfx_dsp as d
from sfx_dsp import SR, secs
from sfx_presets import preset, sound

sound("fart_squish_splat", "Fart, squish, splat")
sound("cartoon_set", "Cartoon set")
sound("horror_sting", "Horror")
sound("ghost_wail", "Ghost, theremin")

# Peterson and Barney 1952, male vowel formants F1, F2, F3 in Hz [S]
VOWELS = {
    "i": (270, 2290, 3010), "I": (390, 1990, 2550), "e": (530, 1840, 2480), "ae": (660, 1720, 2410),
    "a": (730, 1090, 2440), "aw": (570, 840, 2410), "U": (440, 1020, 2240), "u": (300, 870, 2240),
    "uh": (640, 1190, 2390), "er": (490, 1350, 1690),
}
FREE_BAR = (1.0, 2.758, 5.4, 8.9, 13.3)          # a uniform free bar: 2.758 and 5.4 [S], the upper two [I]
MEMBRANE = (1.0, 1.594, 2.136, 2.296, 2.653, 2.918)   # an ideal circular membrane [K]
TIMPANI = (1.0, 1.5, 1.99, 2.44, 2.89)           # the kettledrum's near-harmonic family [K]


# ---------------------------------------------------------------- helpers
def bpts(n, pts, geo=False):
    """A curve through (seconds, value) points. geo=True moves evenly in pitch, which is what a frequency curve needs."""
    t = np.arange(n) / SR
    ts, vs = [p[0] for p in pts], np.array([p[1] for p in pts], dtype=float)
    return np.exp(np.interp(t, ts, np.log(vs))) if geo else np.interp(t, ts, vs)


def wander(n, rng, hz):
    """Smooth random drift within about +/-1 that changes direction roughly `hz` times a second (an unsteady hand or breath)."""
    k = int(n / SR * hz * 2) + 4
    pts = rng.uniform(-1.0, 1.0, k)
    pos = np.linspace(0.0, k - 1.001, n)
    i = pos.astype(int)
    f = 0.5 - 0.5 * np.cos(np.pi * (pos - i))
    return pts[i] * (1.0 - f) + pts[i + 1] * f


def reson(x, f, q):
    """One fixed resonance (a peak filter with unit gain at its centre)."""
    b, a = signal.iirpeak(min(f, SR * 0.45), q, fs=SR)
    return signal.lfilter(b, a, x, axis=0)


def formants(x, freqs, q=(6.0, 8.0, 10.0), gain=(1.0, 0.5, 0.125)):
    """Parallel vowel resonances. Each centre is a number or a per-sample curve, so a vowel can morph into another."""
    out = np.zeros(len(x))
    for f, qq, g in zip(freqs, q, gain):
        out += g * (reson(x, f, qq) if np.isscalar(f) else d.sweep(x, "bp", f, q=qq))
    return out


def vowel_path(n, seq, scale=1.0):
    """Three formant curves that pass through named vowels at given times: [(seconds, "u"), (seconds, "aw"), ...]."""
    return [bpts(n, [(t, VOWELS[v][k] * scale) for t, v in seq], geo=True) for k in range(3)]


def pulse_train(f, rng, duty=0.15, jitter=0.08, amp_var=0.3, snap=False, alt=None):
    """Puffs of air at a wandering rate: each period is jittered and each puff has its own size, so it never becomes a buzzer.

    snap=True makes each puff build and then shut at once (a flap slapping closed), which is far richer in overtones than a rounded puff.
    alt=(depth, seconds) makes puffs alternate big and small at the start, fading out over `seconds`: a flap that has not yet
    settled, which the ear hears as a rasp an octave down (the recorded everyday fart starts this way).
    """
    n = len(f)
    y, pos, k = np.zeros(n), 0.0, 0
    while pos < n - 1:
        per = SR / f[int(pos)] * (1.0 + rng.uniform(-jitter, jitter))
        w = max(4, int(per * duty))
        i = int(pos)
        m = min(w, n - i)
        shape = np.linspace(0.0, 1.0, w) ** 2 if snap else np.hanning(w)
        g = 1.0 + rng.uniform(-amp_var, amp_var)
        if alt:
            g *= 1.0 + alt[0] * (1.0 if k % 2 else -1.0) * max(0.0, 1.0 - pos / (alt[1] * SR))
        y[i:i + m] += shape[:m] * g
        pos += per
        k += 1
    return y


def bubbles(n, rng, count, t0, t1, r_mm=(1.5, 6.0), rise=(0.1, 0.6), dec=(0.008, 0.025), skew=1.0):
    """Air bubbles in liquid: each a sine at the Minnaert pitch for its radius (f = 3260 / radius in mm [S]), rising as
    it ends. skew > 1 crowds the bubbles toward t0."""
    y = np.zeros(n)
    for _ in range(count):
        u = rng.random() ** skew
        at = secs(t0 + (t1 - t0) * u)
        r = rng.uniform(*r_mm)
        f0, tau = 3260.0 / r, rng.uniform(*dec)
        m = min(secs(tau * 6.0), n - at)
        if m < 8:
            continue
        tt = np.arange(m) / SR
        fr = f0 * (1.0 + rng.uniform(*rise) * (1.0 - np.exp(-tt / (tau * 0.8))))
        blip = np.sin(2 * np.pi * np.cumsum(fr) / SR) * np.exp(-tt / tau) * np.minimum(tt / 0.001, 1.0)
        y[at:at + m] += blip * rng.uniform(0.3, 1.0) * (r / r_mm[1]) ** 0.5
    return y


def bar(f0, n, ratios, t60s, amps, drop=0.0, drop_t=0.03):
    """A struck bar or block: ringing partials whose pitch can sag a little just after the hit, as wood and skins do.
    Unlike sfx_bars.bar, the decays are 60 dB times and the phase follows the sagging pitch."""
    tt = np.arange(n) / SR
    bend = 1.0 + drop * np.exp(-tt / drop_t)
    y = np.zeros(n)
    for r, t60, a in zip(ratios, t60s, amps):
        if f0 * r < SR * 0.45:
            y += a * np.exp(-6.908 * tt / t60) * np.sin(2 * np.pi * np.cumsum(f0 * r * bend) / SR)
    return y


def click(n, rng, lo, hi, t60=0.004):
    """The contact noise of a strike: a few milliseconds of band-limited noise."""
    m = min(n, secs(t60 * 3.0))
    out = np.zeros(n)
    out[:m] = d.bp(rng.standard_normal(m + 64), lo, hi)[64:] * d.decay(m, t60)
    return out


def spring_chirp(x, stages=60, coeff=0.62, stretch=6):
    """A dispersive spring: a chain of stretched all-pass filters delays some frequencies more than others, so a click leaves as a chirp."""
    b = np.zeros(stretch + 1)
    a = np.zeros(stretch + 1)
    b[0], b[stretch], a[0], a[stretch] = coeff, 1.0, 1.0, coeff
    for _ in range(stages):
        x = signal.lfilter(b, a, x)
    return x


def slew(n, notes, rate_oct=1.6, smooth=0.05):
    """A pitch line played by a moving hand: stepped targets [(seconds, hz)] followed at a limited speed in octaves per second."""
    step = 48                                                  # one control value per millisecond
    k = n // step + 2
    tc = np.arange(k) * step / SR
    ts = np.array([p[0] for p in notes])
    target = np.log2(np.array([p[1] for p in notes], dtype=float))[np.clip(np.searchsorted(ts, tc, side="right") - 1, 0, len(notes) - 1)]
    out, lim = np.empty(k), rate_oct * step / SR
    out[0] = target[0]
    for i in range(1, k):
        out[i] = out[i - 1] + np.clip(target[i] - out[i - 1], -lim, lim)
    w = np.hanning(max(3, int(smooth * SR / step)))
    out = np.convolve(np.pad(out, len(w), mode="edge"), w / w.sum(), mode="same")[len(w):-len(w)]
    return 2.0 ** np.interp(np.arange(n) / SR, tc, out)


def note_vibrato(n, onsets, rng, rate=6.0, cents=40.0, delay=0.45, ramp=0.3):
    """Vibrato that waits after each new note and then grows, with a rate that is never quite even (in cents, as a pitch factor)."""
    t = np.arange(n) / SR
    on = np.array(onsets)[np.clip(np.searchsorted(onsets, t, side="right") - 1, 0, len(onsets) - 1)]
    depth = d.lp(np.clip((t - on - delay) / ramp, 0.0, 1.0), 8.0, 1)      # eased, or the pitch would jump as each new note cancels the vibrato
    ph = np.cumsum(rate + 0.5 * wander(n, rng, 0.7)) / SR
    return 2.0 ** (cents * depth * np.sin(2 * np.pi * ph) / 1200.0)


def wrap_tail(x, n):
    """Fold whatever rings on past n samples back onto the start, so a reverberant loop has no seam."""
    out = x[:n].copy()
    extra = x[n:n + n]
    out[:len(extra)] += extra
    return out


def periodic_noise(n, rng, lo, hi):
    """Band noise that repeats exactly every n samples (shaped in the frequency domain), for building seamless beds."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1.0 / SR)
    spec *= np.exp(-0.5 * (np.log2(np.maximum(f, 1.0) / np.sqrt(lo * hi)) / (0.5 * np.log2(hi / lo))) ** 2)
    y = np.fft.irfft(spec, n)
    return y / (np.sqrt(np.mean(y * y)) + 1e-12)


def room(x, rng, t60=0.3, mix=0.08, bright=0.6):
    """A small room, its reverb seeded from rng, so another seed gives another room of the same size."""
    return d.reverb(x, t60=t60, mix=mix, bright=bright, seed=int(rng.integers(1 << 30)))


def thud(n, rng, f_hi=90.0, f_lo=45.0, sweep_t=0.12, t60=0.25, grit=0.5):
    """A body landing: a falling low sine with a burst of dull noise [I]."""
    tt = np.arange(n) / SR
    f = f_lo + (f_hi - f_lo) * np.exp(-tt / (sweep_t / 3.0))
    return d.sine(f) * d.perc(n, 0.002, t60) + grit * d.lp(rng.standard_normal(n) * d.perc(n, 0.001, 0.09), 400.0, 2)


# ================================================================ fart, squish, splat
def _fart(rng, seconds, f_pts, duty=0.35, jit=0.03, res=((480.0, 2.0, 1.0), (250.0, 2.5, 0.2), (900.0, 3.0, 0.4)), top=1500.0, breath=0.08,
          wob=0.2, drive=1.6, drift=0.05, rel=0.15, direct=0.15, low_cut=0.0, air=0.0, air_band=(4000.0, 12000.0), rough=None):
    """Air puffs that snap shut, through a broad resonance near 500 Hz, low-passed and lightly driven.

    As recordings show it [M] (an everyday fart of 1.4 s and three short ones): the puff rate is 100 to 140 Hz and very
    even (clear overtone lines, so little jitter), most energy is at 350 to 700 Hz with the fundamental 15 dB down, the
    start is sudden, and the rate rises at the end instead of falling. low_cut thins the low end, which otherwise sits
    4 to 12 dB above the recordings'; air adds the hiss of the escaping gas, pulsing with the puffs, which the short
    recordings have a lot of above 5 kHz; rough=(depth, seconds) gives the unsettled start (see pulse_train).
    """
    n = secs(seconds)
    f = bpts(n, f_pts, geo=True) * (1.0 + drift * wander(n, rng, 8.0))
    p = pulse_train(f, rng, duty, jit, 0.3, snap=True, alt=rough)
    follow = d.lp(p, 150.0, 1)
    src = p / (p.max() + 1e-9) + breath * rng.standard_normal(n) * follow / (follow.max() + 1e-9)
    y = direct * src
    for fr, q, g in res:
        y = y + g * reson(src, fr, q)
    if low_cut:
        y = d.hp(y, low_cut, 2)
    y = d.lp(y, top, 2)
    y = y * (1.0 + 0.6 * np.exp(-np.arange(n) / SR / 0.03))     # the first puffs are the loudest: it starts with a burst
    shape = 1.0 + wob * wander(n, rng, 6.0)
    y = d.fade(y * shape, 0.004, rel)
    y = d.saturate(y / (np.max(np.abs(y)) + 1e-9), drive)
    if air:                                                    # turbulence: hiss whose loudness rides on each puff of flow
        puff = d.lp(np.maximum(p, 0.0), 400.0, 1)
        hiss = d.bp(rng.standard_normal(n), air_band[0], air_band[1]) * puff / (puff.max() + 1e-9)
        y = y + air * d.fade(hiss * shape, 0.002, rel) / (np.sqrt(np.mean(hiss ** 2)) + 1e-9) * np.sqrt(np.mean(y ** 2))
    return y


@preset("fart_squish_splat", "Short dry fart", "youtube", "accent", level=-20.0, heard="kept",
        use="Someone farts in a comedy edit; short, buzzy brrp")
def fart_squish_splat_fart_toot(rng):
    """An even train of air puffs that snap shut, starting near 165 Hz, settling at about 122 Hz and rising to 150 Hz as
    it ends (the contour of a recorded everyday fart [M]), through a broad resonance near 500 Hz, low-passed at 1.5 kHz,
    dry, with a sudden start. Fitted further to the same recording [M]: a high-pass at 230 Hz (more low end than the
    recording turns a fart into a motor), the first 0.1 s of puffs alternating big and small (which the ear hears as a
    rasp an octave down) and a trace of air hiss at the recording's level, -34 dB above 5 kHz."""
    return d.finish(_fart(rng, 0.3, [(0, 165), (0.05, 135), (0.2, 122), (0.3, 150)], rel=0.08, low_cut=230.0, air=0.025, rough=(0.5, 0.1)))


@preset("fart_squish_splat", "Sharp ripper fart", "realistic", "accent", level=-20.0, heard="kept",
        use="A loud embarrassing fart in a quiet moment; crackly")
def fart_squish_splat_fart_ripper(rng):
    """Fitted to two short recorded farts of 0.1 and 0.2 s [M]: a puff rate of about 100 to 135 Hz, each puff a hard
    crack with energy up to 10 kHz (so the low-pass is open to 6 kHz), the puffs uneven in size. Air hiss at 5 to 11 kHz
    pulses with each puff and a high-pass at 160 Hz thins the lows, both matched against a 0.27 s recording [M]. Over in
    a fifth of a second."""
    return d.finish(_fart(rng, 0.2, [(0, 100), (0.08, 135), (0.2, 110)], duty=0.25, jit=0.08, top=6000.0, breath=0.25, direct=0.8, rel=0.1, drive=2.2,
                          low_cut=160.0, air=0.4, air_band=(5000.0, 11000.0)))


@preset("fart_squish_splat", "Tiny pfft fart", "cartoon", "accent", level=-22.0, heard="kept",
        use="A tiny sneaky fart; a quick puff of air")
def fart_squish_splat_fart_pfft(rng):
    """0.14 s: a soft flutter (puffs at 150 falling to 120 Hz, resonances at 250 and 520 Hz, low-passed at 2 kHz) under
    a puff of air hiss from 5.5 to 16 kHz that rides on each puff. Shaped after a recorded quick fart, whose energy sits
    at 150 to 300 Hz and again above 5 kHz with little in between [M]; it measures within 4 dB of that recording in each
    of eight bands from 30 Hz to 20 kHz."""
    y = _fart(rng, 0.14, [(0, 150), (0.14, 120)], duty=0.3, breath=0.9, res=((250.0, 2.0, 1.0), (520.0, 2.5, 0.4)), top=2000.0,
              rel=0.05, wob=0.1, drive=1.2, low_cut=130.0, air=0.6, air_band=(5500.0, 16000.0))
    return d.finish(y)


def _slap(n, rng, lo, hi, t60, cut_from=7000.0, cut_to=700.0, cut_t=0.12, hold=0.0):
    """The flat wet smack of a splat: broadband noise that closes down, like something soft spreading on a surface. hold keeps it at full level first."""
    tt = np.arange(n) / SR
    x = d.bp(rng.standard_normal(n), lo, hi) * d.perc(n, 0.0005, 99.0) * np.exp(-6.908 * np.maximum(tt - hold, 0.0) / t60)
    return d.sweep(x, "lp", cut_to + (cut_from - cut_to) * np.exp(-tt / (cut_t / 3.0)), q=0.8)


@preset("fart_squish_splat", "Small splat", "youtube", "accent", level=-20.0, heard="kept",
        use="Something soft lands with a wet splat; egg, sauce")
def fart_squish_splat_splat_small(rng):
    """Fitted to a recorded splat [M]: 0.3 s of bright hiss (most energy from 1.4 to 11 kHz, the middle 15 dB down) that
    holds for about a tenth of a second and then dies, over a small low thump, with no clear bubble notes. So: band
    noise from 1.2 to 11 kHz held 0.1 s and closing down slowly to 3 kHz, a quiet thump falling 110 to 60 Hz, and only a
    trace of bubble blips at their Minnaert pitches [S]."""
    n = secs(0.36)
    y = _slap(n, rng, 1200.0, 11000.0, 0.22, cut_from=14000.0, cut_to=3000.0, cut_t=0.3, hold=0.1)
    y = y * (1.0 + 0.5 * wander(n, rng, 40.0)) + 0.5 * thud(n, rng, 110.0, 60.0, 0.08, 0.15, grit=0.3)
    y = y + 0.08 * d.lp(bubbles(n, rng, 8, 0.015, 0.14, r_mm=(1.5, 5.0), dec=(0.004, 0.01), skew=1.8), 3000.0, 2)
    return d.finish(y)


# ================================================================ cartoon set
def _whistle(f, rng, third=0.06, breath=0.2, vib=(6.0, 0.015, 0.15), second=0.12):
    """A slide whistle: nearly a sine with a little 2nd and 3rd harmonic and a trace of breath noise around the note.
    Not odd harmonics only and not breathy: a recorded slide whistle has a clear 2nd harmonic and almost no noise
    between the harmonics [M]."""
    n = len(f)
    t = np.arange(n) / SR
    rate, depth, wait = vib
    f = f * (1.0 + depth * np.clip((t - wait) / 0.15, 0.0, 1.0) * np.sin(2 * np.pi * rate * t + 0.8 * wander(n, rng, 2.0)))
    tone = (d.sine(f) + second * d.sine(2.0 * f) + third * d.sine(3.0 * f)) * (1.0 + 0.06 * wander(n, rng, 12.0))
    nz = rng.standard_normal(n)
    return tone + breath * d.sweep(nz, "bp", f, q=5.0) + 0.004 * d.hp(nz, 3000.0)


@preset("cartoon_set", "Slide whistle up", "cartoon", "accent", level=-21.0, heard="kept",
        use="Something pops up or a character springs upward")
def cartoon_set_slide_whistle_up(rng):
    """A slide whistle: a sine with 12 % 2nd and 6 % 3rd harmonic and a little breath noise in a band that follows the
    note (the tone of a recorded slide whistle: a clear 2nd harmonic, almost no noise between the harmonics [M]),
    gliding evenly in pitch from 450 to 1900 Hz in 0.38 s [I], with a breath chiff at the start and a 6 Hz vibrato
    arriving late. A small room."""
    n = secs(0.42)
    f = bpts(n, [(0, 450), (0.04, 470), (0.38, 1900), (0.42, 1930)], geo=True)
    y = _whistle(f, rng) * bpts(n, [(0, 0), (0.012, 1.0), (0.38, 0.9), (0.42, 0.0)])
    y = y + 0.25 * d.pad_to(click(secs(0.05), rng, 1500.0, 7000.0, 0.008), n)
    return d.finish(room(y, rng, 0.3, 0.08), tail_db=-50.0)


@preset("cartoon_set", "Whistle fall, then thud", "cartoon", "accent", level=-20.0, heard="kept",
        use="A character falls from a height and lands; long drop")
def cartoon_set_slide_whistle_fall_thud(rng):
    """The long cartoon fall: the same whistle sliding from 2000 down to 300 Hz over 1.5 s, falling faster toward the
    end and getting a little quieter as it drops, a 100 ms gap, then a body thud (a sine falling 90 to 45 Hz with a
    burst of dull noise) [I]. The thud, at 1.6 s, is the sync point."""
    n = secs(1.5)
    f = bpts(n, [(0, 2000), (0.5, 1500), (1.1, 800), (1.5, 300)], geo=True)
    w = _whistle(f, rng, vib=(6.0, 0.018, 0.2)) * bpts(n, [(0, 0), (0.015, 1.0), (1.2, 0.75), (1.47, 0.5), (1.5, 0.0)])
    hit = thud(secs(0.45), rng) + 0.3 * d.bp(rng.standard_normal(secs(0.45)), 150.0, 600.0) * d.perc(secs(0.45), 0.001, 0.08)
    y = d.layer([(room(w, rng, 0.35, 0.1), 0.0, -3.0), (room(hit, rng, 0.3, 0.06), 1.6, 0.0)])
    return d.finish(y, tail_db=-50.0), {"thud": 1.6, "start": 0.0}


def _jaw_harp(n, rng, reed, f2, t60):
    """A jaw harp as the recorded cartoon boing shows it: a fixed low reed with every overtone, and one strong mouth resonance that
    picks out overtones between about 900 Hz and 3 kHz. The low overtones are 20 dB under the resonance, the reed's own note 12 dB."""
    src = d.square(reed, n, width=0.06) + 0.3 * d.saw(reed, n)
    y = formants(src, [350.0, f2, f2 * 1.9], q=(4.0, 12.0, 10.0), gain=(0.05, 2.0, 0.25)) + 0.1 * d.lp(src, 110.0, 2)
    return y * d.perc(n, 0.003, t60) + 0.3 * click(n, rng, 2000.0, 6000.0, 0.003)


@preset("cartoon_set", "Jaw-harp boing", "cartoon", "accent", level=-20.0, heard="kept",
        use="A bounce or something snapping back; one boing")
def cartoon_set_jaw_harp_boing(rng):
    """Fitted to a recorded cartoon boing, which is a jaw harp [M]: a reed fixed at 74 Hz for the whole sound, with one
    mouth resonance that starts near 1 kHz, climbs to 1.7 kHz in 0.13 s, dips, jumps to 2.3 kHz at 0.36 s, slides down
    to 1 kHz by 0.48 s and stays there while the reed dies away. Nearly all the energy is at 700 to 2800 Hz. The pitch
    stays put while the resonance moves: 'b-oi-oing'."""
    n = secs(1.5)
    f2 = bpts(n, [(0, 1000), (0.13, 1700), (0.3, 1200), (0.355, 1250), (0.37, 2300), (0.48, 1050), (1.5, 950)], geo=True)
    return d.finish(room(_jaw_harp(n, rng, 74.0, f2, 1.9), rng, 0.3, 0.06), tail_db=-50.0)


@preset("cartoon_set", "Jaw-harp boioioing", "cartoon", "accent", level=-20.0, heard="kept",
        use="A bounce that keeps wobbling; a repeating boing")
def cartoon_set_jaw_harp_boioioing(rng):
    """The same jaw harp (a reed fixed at 78 Hz, one strong mouth resonance), but the mouth opens and closes four times,
    each cycle a little slower and smaller (the resonance swings between about 950 and 2200 Hz), which is how a player
    makes the repeating 'oi'. The recording has a single boing; the repeats extend it [I]."""
    n = secs(1.5)
    t = np.arange(n) / SR
    ph = np.cumsum(bpts(n, [(0, 6.5), (0.8, 4.0), (1.5, 3.5)])) / SR
    open_ = (0.5 - 0.5 * np.cos(2 * np.pi * ph)) * np.clip(1.0 - t / 1.1, 0.0, 1.0) ** 0.5
    return d.finish(room(_jaw_harp(n, rng, 78.0, 950.0 * (2200.0 / 950.0) ** open_, 1.9), rng, 0.3, 0.06), tail_db=-50.0)


@preset("cartoon_set", "Door-stop spring", "cartoon", "accent", level=-20.0, heard="kept",
        use="Something springy wobbles after a flick; metal doorstop")
def cartoon_set_spring_boing(rng):
    """A flicked coil spring, the metal doorstop: five inharmonic partials over 240 Hz (ratios [I]) that all swing in
    pitch together at 11 slowing to 8 Hz (the coil whipping to and fro), by a fifth at first and dying away, while the
    whole note droops 15 % and the brightness swings in time. The register and the droop follow the sfx-kit's
    flicked-spring sound (one partial near 550 Hz drooping to 430 Hz, nothing under 250 Hz) [M]; the wobble here is
    slower and wider than that one's. The wobbling kind of boing, against the jaw-harp kind."""
    n = secs(1.2)
    t = np.arange(n) / SR
    wob = np.sin(2 * np.pi * np.cumsum(bpts(n, [(0, 11.0), (1.2, 8.0)])) / SR)
    depth = 0.2 * np.exp(-t / 0.4)
    droop = bpts(n, [(0, 1.0), (0.4, 0.88), (1.2, 0.85)], geo=True)
    y = np.zeros(n)
    for r, a, t60 in zip((1.0, 2.3, 3.9, 5.8, 8.1), (1.0, 0.8, 0.6, 0.45, 0.3), (3.0, 2.4, 1.8, 1.4, 1.0)):
        y += a * d.sine(240.0 * r * droop * (1.0 + depth * wob)) * d.decay(n, t60)
    y = d.sweep(y, "lp", 1200.0 * 4.0 ** (0.5 + 0.5 * wob * np.exp(-t / 0.5)), q=1.5)
    y = y * d.perc(n, 0.002, 1.8) * d.fade(np.ones(n), 0.0, 0.15) + 0.25 * click(n, rng, 1500.0, 5000.0, 0.003)
    return d.finish(room(y, rng, 0.3, 0.06), tail_db=-50.0)


@preset("cartoon_set", "Spring twang", "cartoon", "accent", level=-21.0, heard="kept",
        use="A coiled spring or slinky lets go; chirpy twang")
def cartoon_set_spring_twang(rng):
    """A click sent down a model spring: 200 stretched all-pass stages hold the low frequencies back, so it leaves as a
    falling chirp about 60 ms long, and it bounces end to end eleven times, each pass 70 ms later, 75 % as strong and
    smeared further. The spring-reverb 'twang', closer to a slinky than to the jaw-harp boing; nothing ties it to a
    recorded cartoon sound [I]."""
    n = secs(1.0)
    cur = np.zeros(n)
    cur[0] = 1.0
    out = np.zeros(n)
    for k in range(12):
        cur = spring_chirp(cur, stages=200, coeff=-0.55, stretch=4) * (0.75 if k else 1.0)
        sh = secs(0.07) * k
        out[sh:] += cur[:n - sh]
    y = d.lp(d.hp(out, 150.0), 5000.0, 2)
    return d.finish(room(y, rng, 0.3, 0.06), tail_db=-50.0)


@preset("cartoon_set", "Ruler twang", "cartoon", "accent", level=-20.0, heard="kept",
        use="Something stiff left quivering; a ruler or diving board")
def cartoon_set_ruler_twang(rng):
    """A ruler held over a table edge and pulled in as it buzzes: the buzz climbs from 38 to 230 Hz over a second (a
    shorter ruler gives a higher note), each cycle slapping the table (a clipped wave with a sharp tick per cycle),
    heard through three body resonances at 420, 1150 and 2600 Hz [I]. 'Bdddrrrrrip', rising."""
    n = secs(1.05)
    f = bpts(n, [(0, 38), (0.25, 46), (0.9, 170), (1.05, 230)], geo=True)
    s = d.sine(f)
    src = np.clip(s, -1.0, 0.3) + 2.0 * np.maximum(s, 0.0) ** 40
    y = 2.0 * reson(src, 420.0, 4.0) + 2.0 * reson(src, 1150.0, 5.0) + 1.2 * reson(src, 2600.0, 4.0) + 0.1 * d.hp(src, 30.0)
    y = y * d.perc(n, 0.002, 1.5) * d.fade(np.ones(n), 0.0, 0.06)
    return d.finish(room(y, rng, 0.25, 0.06), tail_db=-50.0)


def _block(n, rng, f0, t60=(0.25, 0.09, 0.04), hard=1.0):
    """The wood-block family: partials 1 : 2.3 : 4.1, a pitch sag of about 12 % in the first 30 ms, a 3 ms contact click [I]."""
    return bar(f0, n, (1.0, 2.3, 4.1), t60, (1.0, 0.45 * hard, 0.2 * hard), drop=0.12) + 0.35 * hard * click(n, rng, 1500.0, 6000.0, 0.003)


@preset("cartoon_set", "Temple-block bonk", "cartoon", "accent", level=-20.0, heard="kept",
        use="A character gets bonked on the head; hollow knock")
def cartoon_set_bonk_temple_block(rng):
    """One hollow temple block at 330 Hz (partials 1 : 2.3 : 4.1, a 12 % pitch sag in the first 30 ms, a 3 ms contact
    click [I]), with a hollow air resonance an octave below ringing briefly. Darker and more hollow than the `cartoon
    kind=bonk` recipe."""
    n = secs(0.45)
    y = _block(n, rng, 330.0) + 0.5 * bar(165.0, n, (1.0,), (0.12,), (1.0,), drop=0.2)
    return d.finish(room(y, rng, 0.3, 0.07), tail_db=-50.0)


@preset("cartoon_set", "Temple-block run", "cartoon", "jingle", level=-21.0, heard="kept",
        use="A character thinks it over; tick-tock falling blocks")
def cartoon_set_temple_blocks_run(rng):
    """Temple blocks, which usually come as five tuned pentatonically [S], struck high to low 110 ms apart: 659, 587,
    494, 440, 392 and 330 Hz (the tuning is a choice [I]), ending on a double hit of the lowest. The same block as the
    bonk. A 'thinking' or clock figure."""
    parts = []
    for k, f0 in enumerate((659.3, 587.3, 493.9, 440.0, 392.0, 329.6, 329.6)):
        at = 0.11 * k + (0.03 if k == 6 else 0.0)
        parts.append((d.pan(_block(secs(0.35), rng, f0, hard=rng.uniform(0.8, 1.1)), -0.4 + 0.13 * k), at, 0.0 if k >= 5 else -3.0))
    return d.finish(room(d.layer(parts), rng, 0.3, 0.07), tail_db=-50.0)


def _xylo(n, rng, f0, soft=0.5, t60=(0.28, 0.1, 0.05)):
    """A xylophone bar, tuned 1 : 3 : 5 (the first overtone tuned to the 3rd harmonic [S]). Short ring, or it turns into a glockenspiel."""
    y = bar(f0, n, (1.0, 3.0, 5.0), t60, (1.0, 0.4 * (1.5 - soft), 0.15 * (1.5 - soft)))
    m = max(2, secs(0.00008 + 0.0003 * soft))                 # a soft mallet stays on the bar longer and dulls the strike
    return signal.fftconvolve(y, np.hanning(2 * m + 1) / m)[:n] + 0.1 * (1.0 - soft) * click(n, rng, 2000.0, 8000.0, 0.002)


@preset("cartoon_set", "Tiptoe xylophone", "cartoon", "jingle", level=-22.0, heard="kept",
        use="A character sneaks on tiptoe; light and dainty")
def cartoon_set_tiptoe_xylophone(rng):
    """Ten soft xylophone notes 135 ms apart climbing from D5 (587 Hz) in steps of one and two semitones, every second
    note a touch lighter, like two feet. The bars have the xylophone's tuning, 1 : 3 : 5 (the first overtone tuned to
    the third harmonic [S]), and a short ring, or they turn into a glockenspiel. Each note has a mark, step1 to
    step10."""
    semis = (0, 2, 3, 5, 7, 8, 10, 12, 14, 15)
    parts, marks = [], {}
    for k, s in enumerate(semis):
        at = 0.135 * k + (rng.uniform(-0.005, 0.005) if k else 0.0)
        parts.append((_xylo(secs(0.4), rng, 587.33 * 2.0 ** (s / 12.0), soft=0.7), at, -3.0 if k % 2 else 0.0))
        marks[f"step{k + 1}"] = at
    return d.finish(room(d.layer(parts), rng, 0.35, 0.1), tail_db=-50.0), marks


@preset("cartoon_set", "Tiptoe pizzicato", "cartoon", "jingle", level=-21.0, heard="kept",
        use="A big character sneaks around; slow, low plucks")
def cartoon_set_tiptoe_pizzicato(rng):
    """The other classic tiptoe: eight plucked low strings (Karplus-Strong) climbing chromatically from C3 at 210 ms a
    step, each damped short and heard through two body resonances, with a quiet octave on top of every second step.
    Slower and lower than the xylophone tiptoe: a big character sneaking. Marks step1 to step8."""
    parts, marks = [], {}
    for k in range(8):
        f0 = 130.81 * 2.0 ** (k / 12.0)
        n = secs(0.5)
        s = d.lp(d.pluck(f0, n, rng, t60=0.45, bright=0.1), 1400.0, 2)
        s = (s + 0.6 * reson(s, 190.0, 2.5) + 0.4 * reson(s, 330.0, 2.5)) * d.fade(np.ones(n), 0.0, 0.2)
        parts.append((s / np.max(np.abs(s)), 0.21 * k, 0.0))
        if k % 2:
            o = d.lp(d.pluck(f0 * 2.0, n, rng, t60=0.3, bright=0.2), 2200.0, 2)
            parts.append((o / np.max(np.abs(o)), 0.21 * k, -10.0))
        marks[f"step{k + 1}"] = 0.21 * k
    return d.finish(room(d.layer(parts), rng, 0.4, 0.1), tail_db=-50.0), marks


def _bongo(n, rng, f0, slap=0.5):
    """A small hand drum: ideal-membrane partials with a 20 % pitch sag in 25 ms and a 2 ms finger slap [I]."""
    y = bar(f0, n, MEMBRANE, (0.16, 0.1, 0.07, 0.06, 0.05, 0.04), (1.0, 0.5, 0.3, 0.25, 0.15, 0.1), drop=0.2, drop_t=0.025 / 3.0)
    return y + slap * click(n, rng, 800.0, 5000.0, 0.002)


@preset("cartoon_set", "Running bongos", "cartoon", "accent", level=-20.0, heard="kept",
        use="A character winds up and runs off; feet blur")
def cartoon_set_run_bongos(rng):
    """Feet winding up to run: 22 hits on two bongos at 250 and 330 Hz (ideal-membrane partials [K], a 20 % pitch sag in
    25 ms and a 2 ms finger slap [I]), the gap shrinking from 190 ms to 65 ms and the level rising, with odd accents and
    the two drums a little apart in the stereo field. It starts at a walk and ends as a blur; the `go` mark is the last
    hit, where a zip-away would start."""
    parts, at, gap = [], 0.0, 0.19
    for k in range(22):
        hi = k % 2 == 1
        g = -9.0 + 8.0 * k / 21.0 + (2.0 if k % 4 == 0 else 0.0) + rng.uniform(-1.0, 1.0)
        parts.append((d.pan(_bongo(secs(0.22), rng, 330.0 if hi else 250.0, slap=rng.uniform(0.3, 0.6)), 0.3 if hi else -0.3), at, g))
        last = at
        at += gap
        gap = max(0.065, gap * 0.93)
    return d.finish(room(d.layer(parts), rng, 0.3, 0.08), tail_db=-50.0), {"start": 0.0, "go": last}


def _plunger_note(rng, f, seconds, opening, bright=1.0, bump=(400.0, 3.0), closed=750.0):
    """Muted brass: a saw and narrow pulse (nasal), a low-pass that the plunger opens and shuts (little above 4 kHz closed,
    up to 8 kHz open [S]) and a resonant bump that moves under the bell's 1200 Hz cutoff [S]."""
    n = len(f)
    src = d.saw(f) + 0.5 * d.square(f, width=0.3) + 0.05 * rng.standard_normal(n)
    y = d.sweep(src, "lp", closed * (7000.0 * bright / closed) ** opening, q=2.2) + 0.7 * d.sweep(src, "bp", bump[0] * bump[1] ** opening, q=4.0)
    return y * (0.55 + 0.45 * opening)


@preset("cartoon_set", "Muted sad trombone, slow", "cartoon", "jingle", level=-20.0, heard="kept",
        use="A fail, a flop, or a joke that bombs")
def cartoon_set_wah_wah_fail(rng):
    """The sad-trombone gag, fitted to a recording of it [M]: four notes a semitone apart (296, 281, 268, 253 Hz)
    lasting 0.6, 0.68, 0.95 and 1.35 s, each swelling and fading and creeping up about half a semitone as it sounds, and
    very dark (90 % of the energy under 760 Hz), so the plunger-muted brass opens only between about 480 and 630 Hz. The
    last note holds with a slight wobble. Muted brass: a saw and a narrow pulse through a low-pass the plunger opens and
    shuts, with a resonant bump under the bell's 1200 Hz cutoff [S]. Darker and slower than
    `game_over_cartoon_sad_horn`."""
    parts, at = [], 0.0
    for k, (f0, dur) in enumerate(((296.0, 0.6), (281.0, 0.68), (268.0, 0.95), (253.0, 1.35))):
        n = secs(dur - 0.04)
        t = np.arange(n) / SR
        u = t / t[-1]
        f = f0 * 2.0 ** ((-0.3 + 0.6 * u) / 12.0)                               # each note creeps upward, as in the recording
        if k == 3:
            f = f * 2.0 ** (15.0 * np.clip((t - 0.3) / 0.3, 0, 1) * np.sin(2 * np.pi * 5.5 * t) / 1200.0)
        opening = np.sin(np.pi * u) ** 0.7
        env = np.sin(np.pi * np.clip(u * 1.02, 0, 1)) ** 0.5 * (1.0 + (0.12 * np.sin(2 * np.pi * 6.0 * t) if k == 3 else 0.0))
        parts.append((_plunger_note(rng, f, dur, opening, bright=0.09, bump=(450.0, 1.4), closed=480.0) * d.fade(env, 0.015, 0.03), at, 0.0))
        at += dur
    return d.finish(room(d.layer(parts), rng, 0.6, 0.12, bright=0.4), tail_db=-50.0)


def _timp(n, rng, f, t60=1.6, phone=False):
    """A kettledrum whose pitch can move while it rings (the pedal): near-harmonic partials 1 : 1.5 : 2 : 2.44 : 2.89 plus a mallet thump.

    phone=True adds what a small speaker can play: overtones made by driving the drum tone hard (kept only above 250 Hz) and a felt-on-skin tap.
    """
    y = np.zeros(n)
    for r, a, k in zip(TIMPANI + (3.4, 3.9, 4.8), (1.0, 0.8, 0.6, 0.45, 0.35, 0.25, 0.2, 0.15), (1.0, 0.8, 0.6, 0.45, 0.35, 0.25, 0.2, 0.15)):
        y += a * d.sine(f * r) * d.decay(n, t60 * k)
    y = y * d.perc(n, 0.003, 9.0) + 0.6 * d.lp(rng.standard_normal(n) * d.perc(n, 0.001, 0.05), 1500.0, 2)
    if phone:
        y = 0.5 * y + 1.5 * d.hp(d.saturate(y / np.max(np.abs(y)) * 4.0, 4.0), 250.0, 2) + 0.8 * d.bp(rng.standard_normal(n), 500.0, 2500.0) * d.perc(n, 0.001, 0.06)
    return y


@preset("cartoon_set", "Timpani boing", "cartoon", "accent", level=-19.0, heard="kept",
        use="A belly bounce or heavy comic boing; deep, big speakers")
def cartoon_set_timpani_boing(rng):
    """A kettledrum struck at 98 Hz and pedalled up a fifth over 0.45 s, starting 70 ms after the stroke (a drum spans
    about a fifth, and the pedal slides the note while it rings [S]); all its partials slide together. A 'boww-ip' under
    a bounce or a belly. Nearly all of it is under 250 Hz, so a phone speaker plays little of it:
    `cartoon_set_timpani_boing_phone` is for that."""
    n = secs(1.8)
    f = bpts(n, [(0, 98.0), (0.07, 98.0), (0.52, 146.8), (1.8, 146.8)], geo=True)
    return d.finish(room(_timp(n, rng, f), rng, 1.0, 0.15, bright=0.4), tail_db=-50.0)


@preset("cartoon_set", "Timpani boing, phone", "cartoon", "accent", level=-19.0, heard="kept",
        use="A belly bounce or heavy comic boing; heard on phones")
def cartoon_set_timpani_boing_phone(rng):
    """The same drum and the same slide up a fifth, with added overtones (the drum tone driven hard and kept only above
    250 Hz) and a mallet tap at 500 to 2500 Hz, because 96 % of the plain take sits under 250 Hz and a phone plays
    almost none of it. On big speakers it is buzzier and less drum-like than the plain take."""
    n = secs(1.8)
    f = bpts(n, [(0, 98.0), (0.07, 98.0), (0.52, 146.8), (1.8, 146.8)], geo=True)
    return d.finish(room(_timp(n, rng, f, phone=True), rng, 1.0, 0.15, bright=0.4), tail_db=-50.0)


@preset("cartoon_set", "Flexatone wobble", "cartoon", "accent", level=-21.0, heard="kept",
        use="A character shivers or something spooky wobbles")
def cartoon_set_flexatone(rng):
    """A flexatone, a bent steel sheet rattled by two beaters while the thumb bends the pitch [S]: a metallic tone
    (free-bar partials) re-struck about 13 times a second, gliding from 700 up to 1250 Hz and back down to 620 Hz
    (inside the instrument's E5 to E6 range [S]) with an 8 Hz wobble, each stroke with a small wooden clack. The beater
    rate and the glide are guesses [I]."""
    n = secs(1.7)
    t = np.arange(n) / SR
    f = bpts(n, [(0, 700), (0.55, 1250), (0.9, 1150), (1.7, 620)], geo=True) * (1.0 + 0.02 * np.sin(2 * np.pi * 8.0 * t))
    tone = sum(a * d.sine(f * r) for r, a in zip(FREE_BAR[:3], (1.0, 0.25, 0.1)))
    env, clacks, at = np.zeros(n), np.zeros(n), 0.0
    while at < 1.45:
        i = secs(at) if at > 0 else 0
        g = rng.uniform(0.6, 1.0)
        env[i:] = np.maximum(env[i:], g * d.perc(n - i, 0.002, 0.3))
        clacks[i:] += g * click(n - i, rng, 1500.0, 4500.0, 0.003)
        at += (1.0 / 13.0) * rng.uniform(0.85, 1.15)
    y = tone * env * bpts(n, [(0, 0.6), (0.5, 1.0), (1.2, 0.8), (1.7, 0.3)]) + 0.2 * clacks
    return d.finish(room(y, rng, 0.6, 0.12), tail_db=-50.0)


@preset("cartoon_set", "Twinkle run", "cartoon", "accent", level=-22.0, heard="kept",
        use="A character scampers off daintily; quick rising sparkle")
def cartoon_set_twinkle_run(rng):
    """16 small bell-bar notes at 16 a second running up three octaves of a pentatonic scale from C5 to C8, moving left
    to right and ending on a longer top note. The bars have the free-bar partials (1 : 2.76 : 5.4 [S]), the glockenspiel
    family, so it sits close to a magic chime."""
    penta = (0, 2, 4, 7, 9)
    parts = []
    for k in range(16):
        f0 = 523.25 * 2.0 ** ((12 * (k // 5) + penta[k % 5]) / 12.0)
        last = k == 15
        n = secs(1.2 if last else 0.5)
        note = bar(f0, n, FREE_BAR[:3], (1.0, 0.35, 0.12) if last else (0.45, 0.18, 0.07), (1.0, 0.2, 0.05))
        parts.append((d.pan(note, -0.6 + 1.2 * k / 15.0), k / 16.0, 0.0 if last else -4.0 + rng.uniform(-1.5, 1.5)))
    return d.finish(room(d.layer(parts), rng, 0.8, 0.15), tail_db=-50.0)


@preset("cartoon_set", "Siren-whistle whoop", "cartoon", "accent", level=-21.0, heard="kept",
        use="A zany surprise or a character startled into the air")
def cartoon_set_siren_whoop(rng):
    """The siren-whistle toy: a little rotor chopping the breath, so it spins up fast and coasts down. The pitch rises
    from 250 to 1650 Hz in 0.34 s, then falls to 420 Hz over 0.6 s as it fades; four harmonics (a chopped airstream is
    not a pure tone) and a lot of breath. The curve follows from how the toy works [I]. Buzzier than the slide whistle,
    with a spin-down."""
    n = secs(0.95)
    f = bpts(n, [(0, 250), (0.28, 1500), (0.34, 1650), (0.95, 420)], geo=True)
    env = bpts(n, [(0, 0), (0.03, 0.7), (0.3, 1.0), (0.36, 0.9), (0.95, 0.0)])
    tone = sum(a * d.sine(f * h) for h, a in ((1, 1.0), (2, 0.45), (3, 0.2), (4, 0.1)))
    nz = rng.standard_normal(n)
    y = (tone + 0.9 * d.sweep(nz, "bp", f * 2.0, q=3.0) + 0.05 * d.hp(nz, 1500.0)) * env
    return d.finish(room(y, rng, 0.3, 0.08), tail_db=-50.0)


@preset("cartoon_set", "Head hit, birdies", "cartoon", "accent", level=-18.0, heard="kept",
        use="A character is knocked silly; birds circle the head")
def cartoon_set_head_hit_birdies(rng):
    """The hit is three layers on one frame: a low hollow block (280 Hz), a body thump and a wet smack with a few
    bubbles. Then three birds circle the head from 0.4 s: each tweet is a sine chirping up and back near 3 to 5 kHz, in
    little groups, each bird at its own pitch and going round the stereo field about once a second, fading by 2.8 s.
    Marks: the hit, then the birdies."""
    n = secs(0.5)
    hit = _block(n, rng, 280.0, t60=(0.3, 0.12, 0.06), hard=1.4) + 0.4 * thud(n, rng, 110.0, 50.0, 0.1, 0.25) + 0.6 * _slap(n, rng, 800.0, 4500.0, 0.06)
    hit = hit + 0.2 * d.lp(bubbles(n, rng, 8, 0.02, 0.15), 3000.0, 2)
    parts = [(room(hit, rng, 0.35, 0.08), 0.0, 0.0)]
    total = secs(2.4)
    t = np.arange(total) / SR
    for b, (mult, ph) in enumerate(((1.0, 0.0), (1.19, 0.33), (0.87, 0.66))):
        bird, at = np.zeros(total), rng.uniform(0.0, 0.15)
        while at < 2.2:
            for _ in range(int(rng.integers(2, 5))):
                m = secs(rng.uniform(0.05, 0.075))
                u = np.linspace(0.0, 1.0, m)
                fr = 3300.0 * mult * (1.0 + 0.35 * np.sin(np.pi * u) + 0.1 * u)
                i = secs(at)
                if i + m < total:
                    bird[i:i + m] += (d.sine(fr) + 0.15 * d.sine(2.0 * fr)) * np.hanning(m)
                at += 0.11 * rng.uniform(0.9, 1.15)
            at += rng.uniform(0.12, 0.3)
        circ = 2 * np.pi * (1.05 * t + ph)
        bird = bird * (0.7 + 0.3 * np.cos(circ)) * bpts(total, [(0, 0), (0.1, 1.0), (1.6, 0.8), (2.4, 0.0)])
        parts.append((d.pan(bird, 0.85 * np.sin(circ)), 0.4, -5.0))
    return d.finish(d.layer(parts), tail_db=-55.0), {"hit": 0.0, "birdies": 0.4}


@preset("cartoon_set", "Vibraslap rattle", "cartoon", "accent", level=-21.0, heard="kept",
        use="A double-take or jaw-drop reaction; a quick rattle")
def cartoon_set_vibraslap(rng):
    """A vibraslap, a wooden ball that knocks a box of loose pins that rattle [S]: one knock, then about 28 rattle
    bursts over 0.9 s that come closer together and quieter, as a bouncing thing does [I], each a few milliseconds of
    noise through three box resonances between 1.5 and 3.6 kHz. The 'drrrrrt' on a shiver or a double-take."""
    n = secs(1.1)
    f = bpts(n, [(0, 22), (0.9, 40), (1.1, 44)])
    trig = pulse_train(f, rng, duty=0.12, jitter=0.1, amp_var=0.3) * d.decay(n, 1.0)
    nz = rng.standard_normal(n) * trig
    y = reson(nz, 1500.0, 6.0) + 0.8 * reson(nz, 2600.0, 8.0) + 0.6 * reson(nz, 3600.0, 8.0) + 0.2 * nz
    y = y + 0.6 * _block(n, rng, 520.0, t60=(0.08, 0.04, 0.02))
    return d.finish(room(y, rng, 0.3, 0.08), tail_db=-50.0)


@preset("cartoon_set", "8-bit fall and bonk", "8-bit", "accent", level=-22.0, heard="kept",
        use="A character falls and lands in a pixel game")
def cartoon_set_8bit_fall_bonk(rng):
    """The falling whistle on one square channel: semitone steps from 1568 Hz down 30 semitones, two frames a step, with
    a vibrato that flips every frame; then held-sample noise at a low clock for the landing, its 4-bit volume stepping
    down over 14 frames. No room. The landing, at 1.05 s, is the sync point."""
    k = SR // 30
    steps = np.arange(31)
    f = np.repeat(1568.0 * 2.0 ** (-steps / 12.0), k)
    vibrato = np.repeat(np.where(np.arange(len(f) // (SR // 60) + 1) % 2 == 0, 1.0, 1.012), SR // 60)[:len(f)]
    fall = d.square(f * vibrato, width=0.5) * 0.8
    m = SR // 60 * 14
    held = np.repeat(rng.choice([-1.0, 1.0], m // 40 + 1), 40)[:m]
    vol = np.repeat(np.round(15 * np.linspace(1.0, 0.0, 14) ** 1.5) / 15.0, SR // 60)
    at = len(f) / SR + 0.02
    y = d.layer([(fall, 0.0, -4.0), (held * vol, at, 0.0)])
    return d.finish(y, fade_out=0.003), {"bonk": at, "start": 0.0}


# ================================================================ horror
@preset("horror_sting", "Waterphone rising", "horror", "accent", level=-21.0, heard="kept",
        use="Under a slow creepy reveal; eerie metal rising")
def horror_sting_waterphone(rng):
    """A waterphone: fourteen inharmonic partials from 310 Hz to 4 kHz (free-bar ratios plus random extras), bowed one
    after another from low to high over 2.5 s (each fades in over 100 to 400 ms, wobbles 1 to 3 %, then rings for 1 to
    4 s), with the whole pitch bending about 5 % slowly, as the water moving in the bowl does. A 3 s room. No pitch
    range is documented for the instrument, so the register is a guess [I]."""
    n = secs(6.5)
    t = np.arange(n) / SR
    freqs = np.sort(np.concatenate([310.0 * np.array(FREE_BAR), np.exp(rng.uniform(np.log(380.0), np.log(3800.0), 9))]))
    water = 1.0 + 0.05 * np.sin(2 * np.pi * 0.23 * t) * np.clip(t / 2.0, 0.0, 1.0)
    out = np.zeros((n, 2))
    for k, f0 in enumerate(freqs):
        on = 2.5 * k / (len(freqs) - 1) * rng.uniform(0.8, 1.0)
        att, hold, ring = rng.uniform(0.1, 0.4), rng.uniform(0.5, 1.2), rng.uniform(1.0, 4.0)
        env = np.clip((t - on) / att, 0.0, 1.0) * np.exp(-6.908 * np.maximum(t - on - att - hold, 0.0) / ring)
        bowing = np.clip((t - on) / att, 0.0, 1.0) * np.clip((on + att + hold - t) / 0.08, 0.0, 1.0)
        ff = f0 * water * (1.0 + rng.uniform(0.01, 0.03) * wander(n, rng, rng.uniform(0.5, 2.0)))
        tone = d.sine(ff, phase=rng.random()) * (1.0 - 0.5 * bowing + 0.5 * bowing * (0.5 + 0.5 * wander(n, rng, 40.0)) * 1.6)
        out += d.pan(tone * env, rng.uniform(-0.8, 0.8)) * rng.uniform(0.5, 1.0) * (f0 / 310.0) ** -0.3
    return d.finish(d.reverb(out, t60=3.0, mix=0.3, bright=0.6, seed=9), fade_out=0.5, tail_db=-55.0)


@preset("horror_sting", "Broken music box", "horror", "jingle", level=-22.0, heard="kept",
        use="A haunted toy or child's room; tune winds down")
def horror_sting_music_box(rng):
    """A child's music box winding down: a made-up minor-key phrase (no known tune) on comb tines (a clamped bar,
    partials 1 : 6.27 [K]) that starts steady, goes flat note by note, lands on wrong notes a tritone off and slows
    until it stalls, while the whole mechanism sags in pitch as the spring runs out. A faint motor whirr, a dark 2.2 s
    room."""
    semis = (0, 3, 7, 12, 7, 3, 0, 3, 8, 12, 8, 3, 0, 2, 6, 11, 6, 1, 0, 6, -1)
    parts, at, gap = [], 0.0, 0.2
    for k, s in enumerate(semis):
        sour = -6.0 * max(0, k - 8) * rng.random()                        # cents flat, worse as it goes
        f0 = 880.0 * 2.0 ** ((s + sour / 100.0) / 12.0)
        n = secs(1.4)
        note = bar(f0, n, (1.0, 6.27), (1.3, 0.25), (1.0, 0.2)) + 0.15 * click(n, rng, 3000.0, 9000.0, 0.002)
        parts.append((d.pan(note, rng.uniform(-0.3, 0.3)), at, rng.uniform(-3.0, 0.0)))
        at += gap * (rng.uniform(0.9, 1.1) if k > 8 else 1.0)
        gap *= 1.0 if k < 9 else 1.09
    y = d.hp(d.layer(parts), 400.0, 2)                        # tines have no low end; this also takes the thump off each pluck
    n = len(y)
    whirr = d.bp(rng.standard_normal(n), 1800.0, 4200.0) * (0.6 + 0.4 * np.sin(2 * np.pi * 31.0 * np.arange(n) / SR)) * d.fade(np.ones(n), 0.05, 1.5)
    y = y + d.stereo(whirr) * d.db(-34.0)
    y = d.warp(y, bpts(n, [(0, 1.0), (1.8, 1.0), (at, 0.8), (n / SR, 0.74)]))
    return d.finish(d.reverb(y, t60=2.2, mix=0.3, bright=0.3, seed=13), fade_out=0.5, tail_db=-55.0)


# ================================================================ ghost, eerie wail, theremin
def _theremin(f):
    """The theremin's tone [S]: close to a sine with a little asymmetry (2nd and 3rd harmonics), turning toward a clipped,
    all-harmonics semi-square wave in the low register (a measured instrument did this below about 200 Hz)."""
    s = d.sine(f)
    pure = s + 0.08 * d.sine(2.0 * f, phase=0.1) + 0.03 * d.sine(3.0 * f)
    low = np.clip((250.0 - f) / 120.0, 0.0, 1.0)
    return pure * (1.0 - low) + np.tanh(3.0 * (s + 0.15)) * 0.7 * low


@preset("ghost_wail", "Theremin phrase", "sci-fi", "jingle", level=-21.0, heard="kept",
        use="A 1950s flying saucer or B-movie spooky title")
def ghost_wail_theremin_phrase(rng):
    """A theremin: close to a sine with a little 2nd and 3rd harmonic, turning toward a clipped, all-harmonics wave
    below about 200 Hz as a measured instrument does [S]. Every note is reached by a slide limited to 1.6 octaves a
    second, so the octave leaps swoop; vibrato waits 0.45 s after each note and then grows to about +/-45 cents at about
    6 Hz with an uneven rate (borrowed from voice and strings [I]); slow attack, 0.9 s release, a 1.5 s room at 15 %. An
    original seven-note phrase with two big swoops: the B-movie 'ooo-WEEE-ooo'."""
    notes = [(0.0, 392.0), (0.9, 587.3), (1.9, 554.4), (2.7, 1108.7), (3.9, 932.3), (4.9, 466.2), (5.8, 440.0)]
    n = secs(7.6)
    f = slew(n, notes, rate_oct=1.6) * note_vibrato(n, [p[0] for p in notes], rng, rate=6.0, cents=45.0)
    amp = bpts(n, [(0, 0), (0.25, 1.0), (1.75, 0.9), (1.9, 0.6), (2.1, 1.0), (4.8, 0.9), (4.95, 0.55), (5.2, 1.0), (6.7, 0.9), (7.6, 0.0)])
    y = _theremin(f) * amp
    return d.finish(d.reverb(y, t60=1.5, mix=0.15, bright=0.4, seed=2), fade_out=0.2, tail_db=-55.0)


@preset("ghost_wail", "Theremin swoop", "youtube", "accent", level=-21.0, heard="kept",
        use="A quick spooky joke; one wobbly woo-ee-oo")
def ghost_wail_theremin_swoop(rng):
    """The same theremin tone as one gesture for an edit: a slide from 300 up to 1200 Hz and back down to 250 Hz in
    0.9 s with a fast, wide vibrato from the very first instant (7 Hz, +/-50 cents [I]), which is the cheap 1950s sound,
    on purpose. Nearly dry."""
    n = secs(0.95)
    t = np.arange(n) / SR
    f = bpts(n, [(0, 300), (0.38, 1200), (0.5, 1150), (0.95, 250)], geo=True) * 2.0 ** (50.0 * np.sin(2 * np.pi * 7.0 * t) / 1200.0)
    y = _theremin(f) * bpts(n, [(0, 0), (0.06, 0.8), (0.4, 1.0), (0.7, 0.8), (0.95, 0.0)])
    return d.finish(room(y, rng, 0.5, 0.1), tail_db=-50.0)


def _glottal(f):
    """A voice source: a saw softened so its overtones fall away about as fast as a relaxed voice's do."""
    return d.lp(d.saw(f), 900.0, 1)


@preset("ghost_wail", "Ghostly moan", "horror", "accent", level=-21.0, heard="kept",
        use="A ghost appears in a horror scene; human-ish moan")
def ghost_wail_oooo(rng):
    """Two voice-like tones 15 cents either side of a line that glides from 330 up to 520 Hz over 1.2 s and down to
    280 Hz, through the 'oo' formants (300, 870, 2240 Hz at 0, -6 and -18 dB [S]) that open toward 'aw' (570, 840,
    2410 Hz [S]) at the top and close again, with breath through the same filters, vibrato growing after 0.6 s, in a 3 s
    room at 35 %. Human-ish without being a person; at the top of the glide the vowel thins out, as a sung vowel does
    above about 500 Hz."""
    n = secs(3.6)
    t = np.arange(n) / SR
    line = bpts(n, [(0, 330), (1.2, 520), (1.5, 510), (3.0, 285), (3.6, 280)], geo=True)
    curves = vowel_path(n, [(0, "u"), (0.5, "u"), (1.3, "aw"), (2.0, "u"), (3.6, "u")])
    env = bpts(n, [(0, 0), (0.5, 0.8), (1.3, 1.0), (2.6, 0.7), (3.6, 0.0)])
    out = np.zeros((n, 2))
    for cents, pos in ((-15.0, -0.7), (15.0, 0.7)):                       # each voice has its own vibrato and drift, or the pair beats like a tremolo
        vib = 2.0 ** (35.0 * np.clip((t - 0.6) / 0.8, 0.0, 1.0) * np.sin(2 * np.pi * (np.cumsum(5.5 + 0.6 * wander(n, rng, 0.7)) / SR + rng.random())) / 1200.0)
        f = line * vib * 2.0 ** (cents / 1200.0) * (1.0 + 0.008 * wander(n, rng, 1.5))
        src = _glottal(f) + 0.08 * rng.standard_normal(n)
        out += d.pan(formants(src, curves, q=(8.0, 10.0, 12.0), gain=(1.0, 0.5, 0.125)) * env, pos)
    return d.finish(d.reverb(out, t60=3.0, mix=0.35, bright=0.4, seed=14), fade_out=0.6, tail_db=-55.0)


@preset("ghost_wail", "Cartoon ghost woo", "cartoon", "accent", level=-21.0, heard="kept",
        use="A comic ghost says boo in a kids' show")
def ghost_wail_cartoon_woo(rng):
    """A person under a bedsheet: a soft hooting tone (a sine with a little 2nd and 3rd harmonic) through the 'oo'
    formants, the pitch arching from 300 up to 700 Hz and back to 330 Hz while the level swells and falls with it, with
    a wide, slow, wobbly vibrato from the start (5 Hz, up to +/-70 cents) and a short echo. Comic, not frightening."""
    n = secs(2.0)
    t = np.arange(n) / SR
    arch = bpts(n, [(0, 300), (0.25, 340), (0.9, 700), (1.2, 680), (2.0, 330)], geo=True)
    vib = 2.0 ** (70.0 * np.clip(t / 0.7, 0.3, 1.0) * np.sin(2 * np.pi * np.cumsum(5.0 + 0.8 * wander(n, rng, 1.0)) / SR) / 1200.0)
    f = arch * vib
    src = d.sine(f) + 0.25 * d.sine(2.0 * f) + 0.12 * d.sine(3.0 * f) + 0.04 * rng.standard_normal(n)
    y = formants(src, [VOWELS["u"][0] * 1.15, VOWELS["u"][1] * 1.15, 2500.0], q=(4.0, 6.0, 8.0), gain=(1.0, 0.5, 0.1)) + 0.3 * d.sine(f)
    y = y * bpts(n, [(0, 0), (0.2, 0.5), (0.95, 1.0), (1.3, 0.85), (2.0, 0.0)])
    return d.finish(room(d.delay(y, 0.22, 0.3, 0.2), rng, 0.8, 0.15), tail_db=-50.0)


@preset("ghost_wail", "Singing saw", "realistic", "accent", level=-21.0, heard="kept",
        use="Old-time eerie mood; a wavering, voice-like melody")
def ghost_wail_singing_saw(rng):
    """A bowed saw blade gliding between notes across an octave and a half, 660 to 1320 Hz (the instrument spans about
    two octaves [S]), with a vibrato of +/-25 cents at about 5 Hz that waits 0.3 s on each note, a 60 ms attack, faint
    bow noise at 2 to 5 kHz and 1.5 s of ring after the bow lifts. Six harmonics falling as 1/n squared keep it pure and
    glassy rather than organ-like [I]. Voice-like, with slides between every note."""
    notes = [(0.0, 659.3), (1.0, 987.8), (2.1, 880.0), (3.0, 1318.5), (4.3, 1174.7), (5.2, 784.0)]
    n, bow_end = secs(8.0), 6.3
    t = np.arange(n) / SR
    f = slew(n, notes, rate_oct=1.2, smooth=0.08) * note_vibrato(n, [p[0] for p in notes], rng, rate=5.0, cents=25.0, delay=0.3, ramp=0.4)
    tone = sum(d.sine(f * h, phase=rng.random()) / h ** 2 for h in range(1, 7))
    tone = tone + 0.5 * d.sweep(tone, "bp", f * 3.5, q=4.0)
    bowing = bpts(n, [(0, 0), (0.06, 1.0), (bow_end, 1.0), (bow_end + 0.05, 0.0), (8.0, 0.0)])
    env = np.where(t < bow_end, np.clip(t / 0.06, 0.0, 1.0), np.exp(-6.908 * (t - bow_end) / 1.5))
    env = env * (1.0 + 0.1 * wander(n, rng, 1.5))
    y = tone * env + 0.03 * d.bp(rng.standard_normal(n), 2000.0, 5000.0) * bowing
    y = y + 0.08 * d.sine(f * 2.76) * env ** 2
    return d.finish(d.reverb(y, t60=1.8, mix=0.2, bright=0.5, seed=15), fade_out=0.3, tail_db=-55.0)


@preset("ghost_wail", "Howling wind moan", "cinematic", "bed", level=-25.0, heard="kept", loops=True,
        use="Wind howling outside on a haunted night; loops")
def ghost_wail_wind_moan(rng):
    """No oscillator at all: noise through one sharp resonance (Q 16), a slightly different one in each ear, whose pitch
    follows the wind speed (an edge tone rises with the speed of the air), so the gusts are louder and higher together:
    about 270 Hz in a lull, 575 Hz at full strength. The speed is a slow swell with quicker gusts on top. Under it the
    wind's dark rush (noise under 450 Hz) 14 dB down, because a bed's air must sit well under its tone. Low-passed at
    1.6 kHz for distance and dry, because outdoors has almost no reverb. A 20 s seamless loop with a 2 s crossfade."""
    n, xf = secs(20.0), secs(2.0)
    m = n + xf
    speed = np.clip(0.5 + 0.35 * wander(m, rng, 0.3) + 0.15 * wander(m, rng, 1.1), 0.1, 1.0)
    centre = 250.0 * 2.0 ** (1.2 * speed + 0.04 * wander(m, rng, 3.0))
    out = np.zeros((m, 2))
    for pos in (-0.5, 0.5):
        nz = rng.standard_normal(m)
        howl = d.sweep(nz, "bp", centre * (1.0 + 0.015 * pos), q=16.0) * speed ** 1.8
        rush = d.lp(nz, 450.0, 2) * (0.3 + 0.7 * speed)
        rush *= d.db(-14.0) * np.sqrt(np.mean(howl ** 2) / np.mean(rush ** 2))       # a bed's air sits well under its tone
        out += d.pan(howl + rush, pos)
    y = d.loop(d.lp(out, 1600.0, 2), crossfade=xf / SR)
    return d.finish(y, tail_db=None, fade_in=0, fade_out=0)


@preset("ghost_wail", "Eerie drone bed", "horror", "bed", level=-25.0, heard="kept", loops=True,
        use="Under a creepy scene; low hooting drone, looped")
def ghost_wail_eerie_bed(rng):
    """A 16 s bed that is periodic by construction (every pitch and every slow fade completes a whole number of cycles
    in the loop): four low hooting voices in a clashing cluster (110, 116.5, 155.6, 164.8 Hz) through 'oo' formants,
    three glassy high tones with vibrato that come and go, and breath-like band noise, with the 3 s room's tail folded
    back onto the start so the loop has no seam. Sits under dialogue."""
    L = 16.0
    n = secs(L)
    t = np.arange(n) / SR
    q = lambda hz: round(hz * L) / L                          # nearest pitch that fits the loop a whole number of times
    out = np.zeros((n, 2))
    for k, f0 in enumerate((110.0, 116.54, 155.56, 164.81)):
        f0 = q(f0)
        ph = rng.random()
        src = sum(np.sin(2 * np.pi * (f0 * h * t + ph * h)) / h for h in range(1, 13))
        v = formants(np.tile(src, 2), list(VOWELS["u"]), q=(6.0, 8.0, 10.0))[n:]   # second pass of the period: the filter has settled, so it loops
        fade = 0.5 + 0.5 * np.sin(2 * np.pi * ((k % 3 + 1) * t / L + rng.random()))
        out += d.pan(v * fade ** 2, (-0.6, 0.6, -0.2, 0.2)[k])
    for k, f0 in enumerate((1244.5, 1318.5, 1864.7)):
        f0 = q(f0)
        tone = np.sin(2 * np.pi * f0 * t + 2.5 * np.sin(2 * np.pi * q(5.0 + 0.5 * k) * t))
        fade = np.clip(np.sin(2 * np.pi * ((k + 1) * t / L + rng.random())), 0.0, 1.0) ** 3
        out += 0.12 * d.pan(tone * fade, (0.7, -0.7, 0.0)[k])
    breath = periodic_noise(n, rng, 300.0, 900.0) * (0.5 + 0.5 * np.sin(2 * np.pi * (2 * t / L + 0.3)))
    out += 0.05 * d.stereo(breath)
    y = wrap_tail(d.reverb(out, t60=3.0, mix=0.4, bright=0.35, seed=17), n)
    return d.finish(y, tail_db=None, fade_in=0, fade_out=0)
