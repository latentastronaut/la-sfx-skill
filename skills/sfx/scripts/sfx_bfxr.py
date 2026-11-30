#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "scipy"]
# ///
"""The Bfxr sound generator, in Python: everything Bfxr's synth tab can make, from the same numbers. It registers the
`chip` recipe (at the bottom of this file).

Two engines, because there are two Bfxrs:
  engine="bfxr"   the classic Flash/AIR Bfxr (the default here): 12 waves, the comma-separated copy/paste string
  engine="bfxr2"  the "Bfxr" tab of Bfxr2, the JavaScript rewrite that now runs on the Bfxr site: the same loop with
                  changed timing rules, three sampled waves (voice, fmsyn, rasp) and JSON files

    import sfx_bfxr as bfxr, numpy as np
    rng = np.random.default_rng(7)
    p = bfxr.PRESETS["pickup"](rng)            # the Pickup/Coin button; a dict of every parameter
    x = bfxr.sound(rng, **p)                   # mono float signal at 48000 Hz
    x = bfxr.sound(rng, wave="square", frequency=bfxr.hz_to_frequency(440), sustain=0.2, decay=0.3)
    text = bfxr.to_bfxr(p)                     # paste this into Bfxr
    p = bfxr.from_bfxr("0,0.5,,0.2,...")       # a string copied out of Bfxr (or a Bfxr2 .bfxr file or link)
    q = bfxr.mutate(p, rng)                    # the Mutation button
    q = bfxr.randomize(rng)                    # the Randomize button

This is a port of Bfxr's synthesis loop and buttons (SfxrSynth.as and SfxrParams.as in increpare/bfxr, Copyright 2010
Thomas Vian, Apache-2.0; Bfxr_DSP.js in increpare/bfxr2, Copyright (c) 2021 Stephen Lavelle, MIT), not a new design:
the synthesis constants and quirks are theirs. The design goes back to sfxr by Tomas Pettersson.

This file is modified from those originals. It is translated from ActionScript and JavaScript to Python with numpy, and
the oscillator is vectorised (`_slow` is the literal sample-by-sample port it is tested against; `uv run
scripts/sfx_bfxr.py` runs the checks). It adds bounds on the inputs (finite numbers, `MAX_SECONDS`, `MAX_HARMONICS`),
resampling to 48 kHz, and a DC-blocking filter (`dc_free`) in the `chip` recipe and its presets; those are this
port's, not Bfxr's. THIRD_PARTY.md, beside SKILL.md, has the full licence notices and the list of changes.

Bfxr works at 44100 Hz with the oscillator 8 times oversampled (352800 Hz). `sound` resamples the result to 48000 Hz,
so pitches and lengths stay what Bfxr gives; `native` returns Bfxr's own 44100 Hz samples.
"""
import json
import math

import numpy as np
from scipy import signal

import sfx_dsp as d
from sfx_dsp import SR
from sfx_recipes import LEVELS, recipe

NATIVE_SR = 44100
OVERSAMPLE = 8
MAX_SECONDS = 30.0        # the oscillator holds 8 values per output sample, so the length is capped to keep memory small
# 6250 copies of the wave: on the lowest note Bfxr plays (frequency 0, 3.528 Hz) the last of them is at 22 kHz, half of
# Bfxr's 44100 Hz, so any copy beyond can only alias. Each copy is another pass over the sound, so a huge value hangs.
MAX_HARMONICS = 625.0
_CHUNK = 32768

WAVES = ("square", "saw", "sine", "white", "triangle", "pink", "tan", "whistle", "breaker", "bitnoise", "holo", "buzz",
         "rasp", "fmsyn", "voice")
# The number each engine saves for a wave (its waveType).
WAVE_IDS = {
    "bfxr": ("square", "saw", "sine", "white", "triangle", "pink", "tan", "whistle", "breaker", "bitnoise", "holo", "buzz"),
    "bfxr2": ("square", "saw", "sine", "white", "triangle", "rasp", "tan", "whistle", "breaker", "bitnoise", "fmsyn", "voice"),
}
_WAVE_ALIAS = {"sin": "sine", "noise": "white", "tri": "triangle"}
_HOLO = ("square", "saw", "sine", "white", "triangle", "pink", "tan", "whistle", "breaker", None)   # holo's slot 9 is silent

# name, Bfxr's name, Bfxr2's name, default, low, high, description
_T = [
    ("wave", "waveType", "waveType", "sine", 0, 11,
     "Shape of the wave, by name. From sfxr: square (hollow, the classic chip tone), saw (raspy), sine (pure), white (noise; "
     "'frequency' sets how coarse it is). Bfxr's own: triangle (soft, clear), pink (softer noise), tan (harsh, distorts), "
     "whistle (a sine plus a quiet one 20 times higher), breaker (a smoother triangle), bitnoise (1-bit noise as in 8-bit sound "
     "chips), buzz (bitnoise with a short repeat: a digital clang), holo (a dense mix of the others). Bfxr2's sampled waves: "
     "voice, fmsyn, rasp. Every wave plays on either engine; a number means that engine's own waveType."),
    ("volume", "masterVolume", "masterVolume", 0.5, 0, 1,
     "Level before compression; the gain is volume squared (0.5 is Bfxr's fixed setting). The file's level is set when it is "
     "saved, so this matters only for how hard the compression bites."),
    ("attack", "attackTime", "attackTime", 0.0, 0, 1,
     "Fade-in time: seconds = value squared x 2.27 (0 instant, 0.1 = 23 ms, 0.3 = 0.2 s, 1 = 2.27 s)."),
    ("sustain", "sustainTime", "sustainTime", 0.3, 0, 1,
     "Time at full level, same scale as attack (0.1 = 23 ms, 0.3 = 0.2 s, 0.5 = 0.57 s). Never under 0.01."),
    ("punch", "sustainPunch", "sustainPunch", 0.0, 0, 1,
     "Extra level at the start of the sustain that falls away over it: 0 flat, 0.5 starts at double, 1 starts at triple."),
    ("decay", "decayTime", "decayTime", 0.4, 0, 1,
     "Fade-out time, same scale as attack (0.2 = 91 ms, 0.4 = 0.36 s, 0.7 = 1.1 s). attack + sustain + decay under 0.18 is "
     "stretched up to 0.18, as in Bfxr."),
    ("compression", "compressionAmount", "compressionAmount", 0.3, 0, 1,
     "Squashes loud and quiet together: each sample becomes sample^(1/(1+4c)). 0 off; 0.3 is the Bfxr default and already "
     "makes fades end abruptly; 1 turns nearly everything into a square. The Bfxr2 engine defaults to 0."),
    ("frequency", "startFrequency", "frequency_start", 0.3, 0, 1,
     "Starting pitch: Hz = 352800 / int(100 / (value^2 + 0.001)). 0.1 = 39 Hz, 0.2 = 145 Hz, 0.3 = 321 Hz, 0.4 = 569 Hz, "
     "0.5 = 886 Hz, 0.7 = 1738 Hz, 1 = 3564 Hz. hz_to_frequency(hz) converts. bitnoise and buzz use value + 0.5 instead."),
    ("min_frequency", "minFrequency", "min_frequency_relative_to_starting_frequency", 0.0, 0, 1,
     "Stops the sound when a downward slide reaches this pitch (same scale as frequency; 0 = never stop). Bfxr: silence to "
     "the end of the envelope. Bfxr2: the value is relative to the start pitch (0 to 0.99) and the sound is cut short there."),
    ("slide", "slide", "frequency_slide", 0.0, -1, 1,
     "Pitch slide: positive up, negative down. An octave takes 1.6 s at 0.1, 0.2 s at 0.2, 58 ms at 0.3, 13 ms at 0.5."),
    ("delta_slide", "deltaSlide", "frequency_acceleration", 0.0, -1, 1,
     "Speeds the slide up over time (positive: rising faster and faster). Opposite sign to slide makes the pitch turn round."),
    ("vibrato_depth", "vibratoDepth", "vibratoDepth", 0.0, 0, 1,
     "Depth of the pitch wobble: the period swings by half this value (0.2 = 10 percent either way, 1 = 50 percent)."),
    ("vibrato_speed", "vibratoSpeed", "vibratoSpeed", 0.0, 0, 1,
     "Rate of the wobble: Hz = value squared x 70 (0.3 = 6 Hz, 0.5 = 18 Hz, 1 = 70 Hz, a growl)."),
    ("harmonics", "overtones", "overtones", 0.0, 0, 1,
     "Adds copies of the wave at 2x, 3x ... the pitch: int(value x 10) copies (0.1 = one, 1 = ten). Thickens the tone. At most "
     "625 (6250 copies): by then even the lowest note, frequency 0 (3.5 Hz), has copies up to 22 kHz, and more can only alias."),
    ("harmonics_falloff", "overtoneFalloff", "overtoneFalloff", 0.0, 0, 1,
     "How fast those copies get quieter: each is (1 - value) times the one before (0 all equal and loud, 0.5 halving)."),
    ("jump_repeat", "changeRepeat", "pitch_jump_repeat_speed", 0.0, 0, 1,
     "How often the two pitch jumps are undone and start over, which makes an arpeggio. Bfxr: every 0.45 s at 0, 0.25 s at "
     "0.5, 42 ms at 1, and the onsets shrink in step. Bfxr2: never at 0, 50 times a second at 1."),
    ("jump1_amount", "changeAmount", "pitch_jump_amount", 0.0, -1, 1,
     "First pitch jump. Up: pitch x 1/(1 - a^2 x 0.9) (0.3 = x1.09, 0.5 = x1.29, 0.7 = x1.79). Down: pitch / (1 + a^2 x 10) "
     "(-0.3 = /1.9, -0.5 = /3.5). 0 = no jump. The coin sound is one upward jump."),
    ("jump1_onset", "changeSpeed", "pitch_jump_onset_percent", 0.0, 0, 1,
     "When the first jump happens. Bfxr: higher is sooner, after (1 - value)^2 x 0.45 s (0.5 = 0.11 s, 0.7 = 42 ms, "
     "1 = at once; at 0 the jump in effect never comes, because the jump cycle starts over first). Bfxr2: the fraction of the sound "
     "(or of the jump cycle) that passes before the jump; 1 = at once."),
    ("jump2_amount", "changeAmount2", "pitch_jump_2_amount", 0.0, -1, 1, "Second pitch jump, same scale as the first."),
    ("jump2_onset", "changeSpeed2", "pitch_jump_onset2_percent", 0.0, 0, 1, "When the second jump happens, same scale as the first."),
    ("duty", "squareDuty", "squareDuty", 0.0, 0, 1,
     "Square wave only: how lopsided the square is. 0 = half up, half down (hollow); 0.5 = a quarter up (thinner, nasal); "
     "0.9 = a narrow pulse (buzzy); 1 = no pulse left, silence."),
    ("duty_sweep", "dutySweep", "dutySweep", 0.0, -1, 1,
     "Square wave only: moves the duty over time (positive towards thin, negative towards hollow). 0.3 is clearly audible."),
    ("repeat", "repeatSpeed", "repeatSpeed", 0.0, 0, 1,
     "Restarts the pitch slide and the jumps again and again, a stutter. 0 = off. Bfxr: every 0.22 s at 0.3, 0.11 s at 0.5, "
     "19 ms at 0.8. Bfxr2: from once per sound at 0 to 10 times a second at 1, and the filters restart too."),
    ("flanger_offset", "flangerOffset", "flangerOffset", 0.0, -1, 1,
     "Adds a delayed copy of the sound, which hollows out the tone: delay = value squared x 2.9 ms (0.2 = 0.12 ms, 0.5 = 0.7 ms)."),
    ("flanger_sweep", "flangerSweep", "flangerSweep", 0.0, -1, 1,
     "Moves that delay over time, the 'jet' sweep. Negative values sweep the delay down towards zero; -0.2 is typical."),
    ("lowpass", "lpFilterCutoff", "lpFilterCutoff", 1.0, 0, 1,
     "Removes highs above the cutoff. 1 = off, and anything under 1 already dulls the sound: measured -3 dB points are "
     "0.9 = 7 kHz, 0.7 = 10 kHz, 0.5 = 7 kHz, 0.3 = 3 kHz, 0.2 = 1 kHz, 0.1 = 110 Hz (little is left). 0 lets nothing through."),
    ("lowpass_sweep", "lpFilterCutoffSweep", "lpFilterCutoffSweep", 0.0, -1, 1,
     "Moves the low-pass cutoff over time: positive opens it (brighter), negative closes it (duller)."),
    ("lowpass_resonance", "lpFilterResonance", "lpFilterResonance", 0.0, 0, 1,
     "Rings at the low-pass cutoff: 0 smooth, 0.5 lifts a band at the cutoff by about 14 dB (a whistle), 1 by about 25 dB. "
     "Only heard when lowpass is under 1."),
    ("highpass", "hpFilterCutoff", "hpFilterCutoff", 0.0, 0, 1,
     "Removes lows below about value squared x 5.6 kHz (0.1 = 56 Hz, 0.3 = 500 Hz, 0.5 = 1.4 kHz). 0 = off. Thins a sound."),
    ("highpass_sweep", "hpFilterCutoffSweep", "hpFilterCutoffSweep", 0.0, -1, 1,
     "Moves the high-pass cutoff over time: positive thins the sound as it goes, negative lets the lows back in."),
    ("crush", "bitCrush", "bitCrush", 0.0, 0, 1,
     "Lowers the sample rate by holding samples (gritty, lo-fi). 0 already holds every second sample, as Bfxr does "
     "(22 kHz); 0.3 = 11 kHz, 0.5 = 9 kHz, 0.7 = 5 kHz, 0.9 = 1.5 kHz."),
    ("crush_sweep", "bitCrushSweep", "bitCrushSweep", 0.0, -1, 1,
     "Moves the crush over time: positive gets grittier, negative cleaner."),
]
NAMES = tuple(t[0] for t in _T)
PARAMS = {t[0]: (t[3], t[4], t[5], t[6]) for t in _T}
PARAMS["engine"] = ("bfxr", None, None,
                    "Which Bfxr to be: 'bfxr' (the classic Flash/AIR program) or 'bfxr2' (the Bfxr tab of the JavaScript rewrite). "
                    "The same numbers do not give the same sound in both: the jump, repeat, min_frequency and crush_sweep rules differ.")
# Where Bfxr2's default or range is not the classic one: name -> (default, low, high).
BFXR2_PARAMS = {"wave": ("square", 0, 11), "decay": (0.4, 0.03, 1), "compression": (0.0, 0, 1), "slide": (0.0, -0.5, 0.5),
                "min_frequency": (0.0, 0, 0.99), "duty": (0.0, 0, 0.99), "lowpass": (1.0, 0.01, 1)}
_OLD = {t[1]: t[0] for t in _T}                 # Bfxr's name -> ours
_NEW = {t[2]: t[0] for t in _T}                 # Bfxr2's name -> ours
_OLD_ORDER = NAMES                              # the order of the values in Bfxr's string
_NEW_ORDER = ("volume", "wave", "attack", "sustain", "punch", "decay", "compression", "frequency", "slide", "delta_slide",
              "min_frequency", "vibrato_depth", "vibrato_speed", "jump_repeat", "jump1_amount", "jump1_onset", "jump2_amount",
              "jump2_onset", "harmonics", "harmonics_falloff", "duty", "duty_sweep", "repeat", "flanger_offset", "flanger_sweep",
              "lowpass", "lowpass_sweep", "lowpass_resonance", "highpass", "highpass_sweep", "crush", "crush_sweep")
_NEW_NAME = {t[0]: t[2] for t in _T}
_OLD_NAME = {t[0]: t[1] for t in _T}

# Bfxr2's three sampled single-cycle waves, 256 unsigned 16-bit values each (Adventure Kid Waveforms hvoice_0012,
# fmsynth_0012 and granular_0044, CC0, as they stand in js/audio/AKWF.js of increpare/bfxr2).
_TABLES = {
    "voice": (
        33078, 34077, 35044, 36007, 36938, 37805, 38590, 39410, 40186, 40979, 41828, 42751, 43765, 44750, 45625, 46506, 47377, 48459, 49580, 50412, 51254,
        52132, 53054, 53969, 55064, 56224, 57157, 57762, 58474, 59326, 60025, 60421, 60707, 60933, 61192, 61199, 60011, 57771, 55825, 55237, 55020, 53932,
        51409, 48089, 45399, 44422, 44106, 42490, 39350, 35232, 30729, 27122, 25230, 23798, 21402, 18034, 14910, 12701, 11362, 10543, 9717, 8561, 7008, 4596,
        1765, 131, 201, 1146, 2023, 2735, 3299, 3911, 5049, 7131, 9717, 11930, 13324, 14032, 14722, 16044, 18235, 21043, 24261, 27245, 29408, 31047, 33083,
        35737, 38158, 39841, 40886, 41556, 42213, 43245, 44552, 45917, 47119, 47870, 48264, 48770, 49539, 49925, 49668, 49229, 48873, 48432, 47913, 47384,
        46902, 46605, 46302, 45760, 45142, 44704, 44318, 43802, 43332, 43042, 42636, 41996, 41337, 40780, 40348, 40072, 39783, 39377, 39035, 38729, 38329,
        37958, 37837, 37831, 37639, 37223, 36573, 35566, 34312, 33093, 32117, 31428, 30844, 30079, 29059, 27979, 27098, 26276, 25428, 24454, 23049, 21274,
        19381, 17785, 16557, 15675, 15000, 14446, 13983, 13647, 13422, 13168, 12982, 12753, 12429, 12068, 11998, 12294, 12943, 13955, 15251, 16750, 18381,
        20097, 21804, 23476, 25102, 26674, 28171, 29696, 31260, 32930, 34804, 36952, 39192, 41282, 43127, 44699, 46099, 47372, 48514, 49476, 50175, 50618,
        50888, 51099, 51305, 51404, 51383, 51221, 50812, 50133, 49166, 47971, 46660, 45347, 44055, 42645, 40991, 39107, 37176, 35376, 33764, 32251, 30646,
        28956, 27272, 25659, 24192, 22866, 21633, 20368, 19107, 17971, 16966, 16123, 15408, 14840, 14468, 14309, 14374, 14559, 14792, 14960, 15096, 15298,
        15643, 16099, 16589, 17068, 17606, 18341, 19312, 20471, 21661, 22740, 23624, 24392, 25151, 25945, 26715, 27439, 28051, 28700, 29403, 30342, 31272,
        32180
    ),
    "fmsyn": (
        33063, 33949, 34766, 35596, 36388, 37173, 37929, 38666, 39379, 40067, 40731, 41364, 41976, 42552, 43106, 43625, 44121, 44580, 45016, 45417, 45794,
        46139, 46456, 46745, 47012, 47248, 47464, 47656, 47829, 47980, 48113, 48229, 48329, 48416, 48490, 48551, 48601, 48643, 48676, 48703, 48723, 48736,
        48745, 48748, 48747, 48741, 48728, 48714, 48693, 48667, 48635, 48595, 48550, 48497, 48436, 48364, 48284, 48193, 48090, 47974, 47846, 47706, 47550,
        47380, 47192, 46991, 46774, 46540, 46289, 46023, 45740, 45441, 45125, 44794, 44446, 44084, 43708, 43316, 42915, 42499, 42073, 41634, 41187, 40727,
        40263, 39791, 39311, 38826, 38337, 37843, 37348, 36850, 36350, 35850, 35350, 34852, 34356, 33862, 33369, 32882, 32401, 31923, 31451, 30983, 30524,
        30072, 29626, 29187, 28759, 28338, 27928, 27527, 27135, 26754, 26385, 26024, 25678, 25343, 25020, 24708, 24412, 24128, 23858, 23602, 23360, 23134,
        22922, 22727, 22547, 22383, 22235, 22105, 21991, 21894, 21816, 21755, 21711, 21687, 21680, 21693, 21724, 21775, 21845, 21934, 22044, 22172, 22320,
        22487, 22677, 22885, 23113, 23363, 23631, 23921, 24229, 24558, 24908, 25279, 25671, 26081, 26514, 26965, 27437, 27932, 28443, 28979, 29533, 30108,
        30703, 31318, 31954, 32607, 33281, 33975, 34687, 35416, 36163, 36925, 37703, 38490, 39289, 40096, 40909, 41719, 42527, 43324, 44108, 44867, 45598,
        46286, 46925, 47500, 47996, 48401, 48694, 48858, 48869, 48707, 48340, 47746, 46886, 45734, 44239, 42380, 40091, 37352, 34077, 30264, 25772, 21005,
        16784, 13147, 10049, 7453, 5312, 3592, 2252, 1258, 572, 166, 4, 62, 308, 722, 1277, 1954, 2735, 3599, 4533, 5522, 6558, 7622, 8712, 9817, 10931,
        12049, 13166, 14275, 15381, 16475, 17558, 18628, 19685, 20730, 21760, 22777, 23780, 24757, 25723, 26697, 27638, 28588, 29498, 30430, 31300, 32236
    ),
    "rasp": (
        32869, 33554, 33950, 34774, 35134, 36047, 36319, 37297, 37454, 38494, 38511, 39617, 39443, 40664, 40161, 41814, 38882, 23368, 22518, 21974, 20997,
        20545, 19523, 19169, 18210, 17982, 17163, 17128, 16552, 16803, 16594, 17281, 17607, 18928, 20002, 22162, 24166, 27270, 30129, 33900, 37194, 41086,
        44210, 47679, 50274, 53080, 55123, 57263, 58843, 60380, 61646, 62635, 63750, 64193, 65294, 65000, 65535, 64171, 65114, 62655, 64487, 59956, 65114,
        36210, 212, 3832, 99, 1558, 1, 510, 0, 197, 120, 547, 1094, 1697, 2901, 3914, 5892, 7586, 10533, 13157, 17216, 20988, 26107, 30361, 35515, 39386,
        43777, 46670, 49891, 51621, 53703, 54463, 55644, 55730, 56241, 55895, 55900, 55320, 54914, 54268, 53486, 52949, 51761, 51561, 49784, 50399, 47306,
        51139, 28999, 14730, 19959, 17550, 20023, 18982, 20690, 20318, 21655, 21737, 22859, 23286, 24286, 24994, 25914, 26840, 27701, 28756, 29549, 30623,
        31268, 32196, 32566, 33184, 33197, 33422, 33100, 32970, 32677, 32843, 32704, 32820, 32726, 32801, 32745, 32785, 32759, 32771, 32771, 32760, 32779,
        32753, 32784, 32751, 32787, 32749, 32786, 32751, 32785, 32753, 32782, 32756, 32779, 32759, 32775, 32762, 32773, 32765, 32771, 32768, 32768, 32769,
        32767, 32769, 32766, 32770, 32766, 32769, 32767, 32770, 32767, 32769, 32767, 32770, 32768, 32768, 32768, 32768, 32768, 32768, 32768, 32768, 32768,
        32767, 32767, 32768, 32767, 32768, 32767, 32768, 32769, 32768, 32768, 32768, 32768, 32768, 32768, 32768, 32767, 32768, 32768, 32768, 32769, 32768,
        32768, 32768, 32767, 32768, 32768, 32769, 32768, 32768, 32767, 32769, 32767, 32769, 32768, 32769, 32767, 32768, 32767, 32768, 32768, 32768, 32768,
        32767, 32770, 32767, 32770, 32766, 32771, 32765, 32772, 32762, 32775, 32757, 32786, 32653, 32303, 32073, 32011, 32104, 32434, 32756, 32768, 32767
    ),
}
_TABLES = {k: np.array(v, dtype=float) / 32768.0 - 1.0 for k, v in _TABLES.items()}


# ---------------------------------------------------------------- parameters
def _engine(name):
    if name not in WAVE_IDS:
        raise ValueError(f"engine must be 'bfxr' or 'bfxr2', not {name!r}")
    return name


def spec(name, engine="bfxr"):
    """(default, low, high) of a parameter in the given engine."""
    if engine == "bfxr2" and name in BFXR2_PARAMS:
        return BFXR2_PARAMS[name]
    return PARAMS[name][:3]


def defaults(engine="bfxr"):
    """Every parameter at the engine's default, plus the engine."""
    _engine(engine)
    out = {n: spec(n, engine)[0] for n in NAMES}
    out["engine"] = engine
    return out


def _wave_name(w, engine):
    if isinstance(w, str):
        k = _WAVE_ALIAS.get(w.strip().lower(), w.strip().lower())
        if k not in WAVES:
            raise ValueError(f"wave {w!r} is not one of {', '.join(WAVES)}")
        return k
    if isinstance(w, bool) or not isinstance(w, (int, float, np.integer, np.floating)) or not math.isfinite(w):
        raise ValueError(f"wave must be a name or a number, not {w!r}")
    ids = WAVE_IDS[engine]
    if not 0 <= int(w) < len(ids):
        raise ValueError(f"wave number {w!r} is outside 0..{len(ids) - 1}, the waveType numbers of {engine}")
    return ids[int(w)]


def _full(params):
    """Check the names and values, fill in the defaults. Values outside Bfxr's ranges are kept as they are."""
    engine = _engine(params.get("engine", "bfxr"))
    unknown = [k for k in params if k not in PARAMS]
    if unknown:
        hint = [f"{k} (Bfxr's name for {(_OLD | _NEW)[k]})" for k in unknown if k in _OLD or k in _NEW]
        raise TypeError(f"unknown parameter(s): {', '.join(hint or unknown)}. The parameters are: {', '.join(PARAMS)}")
    out = defaults(engine)
    for k, v in params.items():
        if k == "engine":
            continue
        if k == "wave":
            out[k] = _wave_name(v, engine)
            continue
        if isinstance(v, (bool, str)) or not isinstance(v, (int, float, np.integer, np.floating)) or not math.isfinite(v):
            raise ValueError(f"{k} must be a finite number, not {v!r}")
        out[k] = float(v)
    return out


def hz_to_frequency(hz):
    """The 'frequency' (or 'min_frequency') value that plays nearest to hz. Not for bitnoise and buzz, which add 0.5."""
    if not 0 < hz <= NATIVE_SR * OVERSAMPLE / 8:
        raise ValueError(f"hz must be above 0 and at most {NATIVE_SR}; got {hz!r}")
    period = round(NATIVE_SR * OVERSAMPLE / hz)
    return math.sqrt(max(100.0 / (period + 0.5) - 0.001, 0.0))     # + 0.5: the middle of the values that truncate to this period


def frequency_to_hz(value, wave="square"):
    """The pitch Bfxr plays for a 'frequency' value before any slide, jump or vibrato."""
    v = value + 0.5 if wave in ("bitnoise", "buzz") else value
    return NATIVE_SR * OVERSAMPLE / max(8, int(100.0 / (v * v + 0.001)))


def seconds_to_time(seconds):
    """The attack, sustain or decay value that lasts this long (decay runs 10 samples longer)."""
    return math.sqrt(max(seconds, 0.0) * NATIVE_SR / 100000.0)


def length_seconds(**params):
    """How long the sound is in Bfxr, from the envelope alone (Bfxr2 may cut it shorter)."""
    return _Plan(_full(params)).nout / NATIVE_SR


# ---------------------------------------------------------------- the numbers Bfxr derives once per sound
class _Plan:
    def __init__(self, q):
        self.b2 = b2 = q["engine"] == "bfxr2"
        self.wave = wave = q["wave"]
        a, s, dc = q["attack"], q["sustain"], q["decay"]
        if min(a, s, dc) < 0:
            raise ValueError("attack, sustain and decay cannot be negative")
        s = max(s, 0.01)
        if a + s + dc < 0.18:                                   # MIN_LENGTH: short sounds are stretched, all three parts alike
            m = 0.18 / (a + s + dc)
            a, s, dc = a * m, s * m, dc * m
        self.L0, self.L1, self.L2 = a * a * 100000.0, s * s * 100000.0, dc * dc * 100000.0 + 10
        self.full = full = self.L0 + self.L1 + self.L2
        if full > MAX_SECONDS * NATIVE_SR:
            raise ValueError(f"this sound would last {full / NATIVE_SR:.1f} s; chip stops at {MAX_SECONDS:.0f} s to keep memory small "
                             "(Bfxr's own longest is 6.8 s)")
        self.nout = int(full)                                   # samples written
        self.nloop = math.ceil(full) if b2 else int(full)       # Bfxr2's loop runs to the fraction; its buffer does not
        self.punch = q["punch"]
        self.volume = q["volume"] * q["volume"]

        f, mf = q["frequency"], q["min_frequency"]
        self.minf = mf
        self.period_r = 100.0 / (f * f + 0.001)                 # what a repeat restores
        if b2:
            if mf < 0:
                raise ValueError("min_frequency cannot be negative in the bfxr2 engine (it is raised to the power 0.4)")
            lowest = mf ** 0.4 * f
            self.maxp_r = 100.0 / (lowest * lowest + 0.001)
        else:
            self.maxp_r = 100.0 / (mf * mf + 0.001)
        self.period0, self.maxp0 = self.period_r, self.maxp_r
        if wave in ("bitnoise", "buzz"):                        # these two play half a slider higher
            sf, lf = 0.5 + f, (0.495 + mf / 0.99) if b2 else (0.5 + mf)
            self.period0, self.maxp0 = 100.0 / (sf * sf + 0.001), 100.0 / (lf * lf + 0.001)
            if not b2:                                          # Bfxr2 applies it at the start only, Bfxr at every repeat
                self.period_r, self.maxp_r = self.period0, self.maxp0
        self.slide0 = 1.0 - q["slide"] ** 3 * 0.01
        self.dslide = -q["delta_slide"] ** 3 * 0.000001
        self.vib_speed = q["vibrato_speed"] ** 2 * 0.01
        self.vib_amp = q["vibrato_depth"] * 0.5

        self.square = wave == "square"
        self.duty0 = 0.5 - q["duty"] * 0.5
        self.dsw = -q["duty_sweep"] * 0.00005

        def amount(x):
            return 1.0 - x * x * 0.9 if x > 0.0 else 1.0 + x * x * 10.0
        self.a1, self.a2 = amount(q["jump1_amount"]), amount(q["jump2_amount"])
        jr, o1, o2 = q["jump_repeat"], q["jump1_onset"], q["jump2_onset"]
        if b2:
            self.jump_len = full + jr * (NATIVE_SR / 50 - full) + 32
            self.ts1 = 0 if o1 == 1.0 else o1 * self.jump_len + 32
            self.ts2 = 0 if o2 == 1.0 else o2 * self.jump_len + 32
            self.reset_period = full + q["repeat"] * (NATIVE_SR / 10 - full)
        else:
            k = (1 - jr + 0.1) / 1.1
            self.change_period = k * 20000 + 32
            self.lim1 = int((0 if o1 == 1.0 else int((1.0 - o1) * (1.0 - o1) * 20000 + 32)) * k)
            self.lim2 = int((0 if o2 == 1.0 else int((1.0 - o2) * (1.0 - o2) * 20000 + 32)) * k)
            r = q["repeat"]
            self.rep_limit = 0 if r == 0.0 else int((1.0 - r) * (1.0 - r) * 20000) + 32

        if q["harmonics"] > MAX_HARMONICS:
            raise ValueError(f"harmonics={q['harmonics']:g} is above {MAX_HARMONICS:g} ({int(MAX_HARMONICS * 10)} copies of the wave): by "
                             "then even the lowest note Bfxr plays (frequency 0, 3.5 Hz) has copies up to 22 kHz, half Bfxr's 44100 Hz, "
                             "so more can only alias, and each copy is one more pass over the whole sound")
        self.K = int(q["harmonics"] * 10)
        if self.K < 0:
            raise ValueError("harmonics below 0 leaves no oscillator at all")
        self.falloff = q["harmonics_falloff"]

        if q["crush"] < 0:
            raise ValueError("crush cannot be negative (Bfxr takes its cube root)")
        self.crush0 = 1 - q["crush"] ** (1.0 / 3.0)
        self.crush_sw = -q["crush_sweep"] / full if b2 else -q["crush_sweep"] * 0.000015
        if 1 + 4 * q["compression"] <= 0:
            raise ValueError("compression must be above -0.25")
        self.comp = 1 / (1 + 4 * q["compression"])

        lp, hp = q["lowpass"], q["highpass"]
        self.filters = lp != 1.0 or hp != 0.0
        self.lp_on = lp != 1.0
        self.lp_c0 = lp * lp * lp * 0.1
        self.lp_dc = 1.0 + q["lowpass_sweep"] * 0.0001
        damp = 5.0 / (1.0 + q["lowpass_resonance"] ** 2 * 20.0) * (0.01 + self.lp_c0)
        self.lp_damp = 1.0 - min(damp, 0.8)
        self.hp_c0 = hp * hp * 0.1
        self.hp_dc = 1.0 + q["highpass_sweep"] * 0.0003

        fo, fs = q["flanger_offset"], q["flanger_sweep"]
        self.flanger = fo != 0.0 or fs != 0.0
        self.foff0 = -fo * fo * 1020.0 if fo < 0.0 else fo * fo * 1020.0
        self.fdoff = fs * fs * fs * 0.2


# ---------------------------------------------------------------- the once-per-sample part: pitch, duty, flanger and filter positions
class _Ctl:
    pass


def _control(pl):
    """Bfxr's per-sample bookkeeping, as written there: repeat, pitch jumps, slide, the frequency cutoff, duty sweep,
    flanger offset and high-pass cutoff. Stops at the sample where the frequency cutoff mutes the sound."""
    b2, n = pl.b2, pl.nloop
    periods, duty, fint, hcut, resets = [], [], [], [], []
    period, maxp, slide, dslide = pl.period0, pl.maxp0, pl.slide0, pl.dslide
    d, foff, hc = pl.duty0, pl.foff0, pl.hp_c0
    hp_moves = pl.filters and pl.hp_dc != 0.0
    r1 = r2 = False
    rep_t = cpt = ct1 = ct2 = jt = 0
    muted = None
    for i in range(n):
        if b2:
            if pl.reset_period != 0:
                rep_t += 1
                if rep_t >= pl.reset_period:                   # the repeat: pitch, slide, duty, flanger offset, filters, crush
                    rep_t = 0
                    period, maxp, slide, d, foff, hc = pl.period_r, pl.maxp_r, pl.slide0, pl.duty0, pl.foff0, pl.hp_c0
                    r1 = r2 = False
                    resets.append(i)
            jt += 1
            if jt >= pl.jump_len:                              # the jump cycle starts over: undo both jumps
                jt = 0
                if r1:
                    period /= pl.a1
                    r1 = False
                if r2:
                    period /= pl.a2
                    r2 = False
            if not r1 and jt >= pl.ts1:
                r1 = True
                period *= pl.a1
            if not r2 and jt >= pl.ts2:
                period *= pl.a2
                r2 = True
        else:
            if pl.rep_limit != 0:
                rep_t += 1
                if rep_t >= pl.rep_limit:                      # the repeat: pitch, slide, duty and the jumps start again
                    rep_t = 0
                    period, maxp, slide = pl.period_r, pl.maxp_r, pl.slide0
                    if pl.square:
                        d = pl.duty0
                    cpt = ct1 = ct2 = 0
                    r1 = r2 = False
            cpt += 1
            if cpt >= pl.change_period:
                ct1 = ct2 = cpt = 0
                if r1:
                    period /= pl.a1
                    r1 = False
                if r2:
                    period /= pl.a2
                    r2 = False
            if not r1:
                ct1 += 1
                if ct1 >= pl.lim1:
                    r1 = True
                    period *= pl.a1
            if not r2:
                ct2 += 1
                if ct2 >= pl.lim2:
                    period *= pl.a2
                    r2 = True
        slide += dslide
        period *= slide
        if period > maxp:
            period = maxp
            if pl.minf > 0.0:
                muted = i
                break
        periods.append(period)
        if pl.square:
            d += pl.dsw
            if d < 0.0:
                d = 0.001 if b2 else 0.0
            elif d > 0.5:
                d = 0.5
            duty.append(d)
        if pl.flanger:
            foff += pl.fdoff
            fi = int(foff) if abs(foff) < 2 ** 31 else 0
            if fi < 0:
                fi = -fi
            elif fi > 1023:
                fi = 1023
            fint.append(fi)
        if hp_moves:
            hc *= pl.hp_dc
            if hc < 0.00001:
                hc = 0.00001
            elif hc > 0.1:
                hc = 0.1
        hcut.append(hc)
    c = _Ctl()
    c.n = m = len(periods)
    c.muted = muted
    per = np.array(periods, dtype=float)
    if pl.vib_amp > 0.0:
        per = per * (1.0 + np.sin(np.cumsum(np.full(m, pl.vib_speed))) * pl.vib_amp)
    per = np.where(np.isfinite(per), per, 0.0)
    c.pt = np.clip(np.trunc(per), 8, 2 ** 31 - 1).astype(np.int64)      # int(), then never under 8
    c.duty = np.array(duty, dtype=float) if pl.square else None
    c.fint = np.array(fint, dtype=np.int64) if pl.flanger else None
    c.hcut = np.array(hcut, dtype=float)
    c.resets = [r for r in resets if r < m]
    return c


def _envelope(pl, n):
    """Attack, sustain with punch, decay: the level of each of the first n samples."""
    n0, n1, n2 = int(pl.L0), int(pl.L1) + 1, int(pl.L2) + 1
    parts = [np.arange(1, n0 + 1) * (1.0 / pl.L0)] if n0 else []
    parts.append(1.0 + (1.0 - np.arange(n1) * (1.0 / pl.L1)) * 2.0 * pl.punch)
    parts.append(1.0 - np.arange(n2) * (1.0 / pl.L2))
    env = np.concatenate(parts)[:n]
    return np.concatenate([env, np.zeros(n - len(env))]) if len(env) < n else env


def _crush_index(pl, n, resets):
    """For each sample, the index of the sample the bit crusher is holding (-1: nothing yet, so silence)."""
    if pl.crush0 == 1.0 and pl.crush_sw == 0.0:                 # the default: every second sample
        i = np.arange(n)
        return i - (i % 2 == 0)
    idx, phase, last, freq, sw = [], 0.0, -1, pl.crush0, pl.crush_sw
    rs = set(resets)
    for i in range(n):
        if i in rs:
            freq = pl.crush0
        phase += freq
        if phase > 1:
            phase = 0.0
            last = i
        if pl.b2:
            freq = max(min(freq + (1 + math.sqrt(freq) * (50 * freq - 1)) * sw, 1), 0.00001)
        else:
            freq = max(min(freq + sw, 1), 0)
        idx.append(last)
    return np.array(idx, dtype=np.int64)


# ---------------------------------------------------------------- noise sources
def _lfsr_cycle(tap):
    """One full cycle of Bfxr's 15-bit shift register (tap 1: bitnoise, after the SN76489 chip; tap 3: buzz)."""
    out, s = [], 1 << 14
    for _ in range(1 << 15):
        fb = ((s >> tap) & 1) ^ (s & 1)
        s = (s >> 1) | (fb << 14)
        out.append((~s & 1) - 0.5)
        if s == 1 << 14:
            break
    return np.array(out)


_LFSR = {}


def _lfsr(wave):
    if wave not in _LFSR:
        _LFSR[wave] = _lfsr_cycle(1 if wave == "bitnoise" else 3)
    return _LFSR[wave]


class _PinkSeq:
    """Bfxr's PinkNumber, call by call (five random values, each refreshed half as often as the one before)."""

    def __init__(self, rng):
        self.rng, self.key = rng, 0
        self.white = [int(rng.random() * 25.6) for _ in range(5)]

    def next(self):
        last = self.key
        self.key = 0 if self.key + 1 > 0x1f else self.key + 1
        diff = last ^ self.key
        for i in range(5):
            if diff & (1 << i):
                self.white[i] = int(self.rng.random() * 25.6)
        return sum(self.white) / 64.0 - 1.0

    def rows(self, k):
        return np.array([[self.next() for _ in range(32)] for _ in range(k)])


class _PinkVec:
    """The same numbers as _PinkSeq from the same random stream, many rows at a time."""

    def __init__(self, rng):
        self.rng, self.calls = rng, 0
        self.white = np.floor(rng.random(5) * 25.6)

    def rows(self, k):
        c = self.calls + 1 + np.arange(32 * k)
        changed = np.stack([c % (1 << i) == 0 for i in range(5)])            # value i is redrawn on every 2^i-th call
        nd = changed.sum(axis=0)
        r = np.floor(self.rng.random(int(nd.sum())) * 25.6)
        offs = np.cumsum(nd) - nd
        total = np.zeros(len(c))
        ar = np.arange(len(c))
        for i in range(5):
            at = np.maximum.accumulate(np.where(changed[i], ar, -1))         # the call that last redrew value i
            v = np.where(at >= 0, r[offs[np.maximum(at, 0)] + i], self.white[i])
            self.white[i] = v[-1]
            total += v
        self.calls += 32 * k
        return (total / 64.0 - 1.0).reshape(k, 32)


class _Rows:
    """Noise buffers by number: buffer 0 is filled at the start, buffer w after the w-th time the wave wraps round."""

    def __init__(self, draw):
        self.draw, self.base, self.tab = draw, 0, draw(1)

    def upto(self, lo, hi):
        have = self.base + len(self.tab) - 1
        if hi > have:
            self.tab = np.concatenate([self.tab, self.draw(hi - have)])
        if lo > self.base:
            self.tab, self.base = self.tab[lo - self.base:], lo
        return self.tab, self.base


def _noise(pl, rng, vec):
    """(white rows, pink rows) for this wave, drawn in a fixed order so the fast and slow renders use the same numbers."""
    need_w, need_p = pl.wave in ("white", "holo"), pl.wave in ("pink", "holo")
    if (need_w or need_p) and rng is None:
        raise ValueError(f"the {pl.wave} wave needs a numpy random Generator")
    white = _Rows(lambda k: rng.random((k, 32)) * 2.0 - 1.0) if need_w else None
    pink = _Rows((_PinkVec(rng) if vec else _PinkSeq(rng)).rows) if need_p else None
    return white, pink


# ---------------------------------------------------------------- the oscillator, vectorised
def _sin(pos):
    """Bfxr's quick sine: a parabola and one correction, on the phase 0..1."""
    pos = np.where(pos > 0.5, (pos - 1.0) * 6.28318531, pos * 6.28318531)
    t = np.where(pos < 0, 1.27323954 * pos + .405284735 * pos * pos, 1.27323954 * pos - 0.405284735 * pos * pos)
    return np.where(t < 0, .225 * (t * -t - t) + t, .225 * (t * t - t) + t)


def _shape(w, tp, P, Pf, duty, white_row, pink_row):
    """One wave's value at phase tp of period P (arrays). The noise waves read the buffer the caller hands over."""
    if w == "square":
        return np.where(tp / Pf < duty, 0.5, -0.5)
    if w == "saw":
        return 1.0 - (tp / Pf) * 2.0
    if w == "sine":
        return _sin(tp / Pf)
    if w == "white":
        return white_row((tp * 32 // P) % 32)
    if w == "triangle":
        return np.abs(1 - (tp / Pf) * 2) - 1
    if w == "pink":
        return pink_row((tp * 32 // P) % 32)
    if w == "tan":
        return np.tan(np.pi * tp / Pf)
    if w == "whistle":
        return 0.75 * _sin(tp / Pf) + 0.25 * _sin(((tp * 20) % P) / Pf)
    if w == "breaker":
        amp = tp / Pf
        return np.abs(1 - amp * amp * 2) - 1
    return _TABLES[w][(tp * 256 // P) % 256]


def _osc(pl, sub, P, duty, wc, white, pink):
    """Raw oscillator output for a block: sub = phase at each of the 8 sub-samples, wc = how often the wave has wrapped by then."""
    Pf = P.astype(float)
    acc = np.zeros(sub.shape)
    wave = pl.wave
    wrow = prow = None
    if wave in ("white", "pink"):
        tab, base = (white if wave == "white" else pink).upto(int(wc.min()), int(wc.max()))
        rel = wc - base
        wrow = prow = lambda slot: tab[rel, slot]
    if wave in ("bitnoise", "buzz"):
        cyc = _lfsr(wave)
        bit = np.where(wc == 0, 0.0, cyc[(wc - 1) % len(cyc)])
    if wave == "holo":
        slot = (sub // 4) % 10
        Pb, Pfb = np.broadcast_to(P, sub.shape), np.broadcast_to(Pf, sub.shape)
        masks = [(_HOLO[t], slot == t) for t in range(9)]
        w0, p0 = white.tab[0], pink.tab[0]
    strength = 1.0
    for k in range(pl.K + 1):
        tp = (sub * (k + 1)) % P
        if wave == "holo":                                     # a different wave every 4 steps of the phase, in a ring of 10
            v = np.zeros(sub.shape)
            for name, m in masks:
                if m.any():
                    v[m] = _shape(name, tp[m], Pb[m], Pfb[m], pl.duty0, lambda s: w0[s], lambda s: p0[s])
        elif wave in ("bitnoise", "buzz"):
            v = bit
        else:
            v = _shape(wave, tp, P, Pf, duty, wrow, prow)
        acc += strength * v
        strength *= (1 - pl.falloff)
    return acc


def _phases(pt):
    """The phase counter at the start of every sample, and how many times the wave wrapped during it.

    Bfxr adds 1 to the phase 8 times per sample and takes the period off once whenever it is reached. While the phase
    is under the period that is plain arithmetic; when the period has just dropped below the phase, the 8 steps are
    done one by one here ('odd' samples) so the result stays exact."""
    start, nwrap, odd_i, odd_rows, odd_flags = [], [], [], [], []
    ph = 0
    for i, P in enumerate(pt.tolist()):
        start.append(ph)
        if ph < P:
            ph += 8
            if ph >= P:
                ph -= P
                nwrap.append(1)
            else:
                nwrap.append(0)
        else:
            row, flags = [], []
            for _ in range(8):
                ph += 1
                if ph >= P:
                    ph -= P
                    flags.append(1)
                else:
                    flags.append(0)
                row.append(ph)
            odd_i.append(i)
            odd_rows.append(row)
            odd_flags.append(flags)
            nwrap.append(sum(flags))
    nwrap = np.array(nwrap, dtype=np.int64)
    return (np.array(start, dtype=np.int64), np.cumsum(nwrap) - nwrap, np.array(odd_i, dtype=np.int64),
            np.array(odd_rows, dtype=np.int64).reshape(-1, 8), np.array(odd_flags, dtype=np.int64).reshape(-1, 8))


def _filter_loop(x, pl, c):
    """Low-pass and high-pass, one sub-sample at a time (needed when a cutoff moves)."""
    out = [0.0] * len(x)
    xs = x.tolist()
    g = (1.0 - c.hcut).tolist()
    rs = set(c.resets)
    lp_on, dc, damp = pl.lp_on, pl.lp_dc, pl.lp_damp
    pos = dpos = hp = 0.0
    cut = pl.lp_c0
    for i in range(c.n):
        if i in rs:
            pos = dpos = hp = 0.0
            cut = pl.lp_c0
        gi = g[i]
        for t in range(8 * i, 8 * i + 8):
            old = pos
            cut *= dc
            if cut < 0.0:
                cut = 0.0
            elif cut > 0.1:
                cut = 0.1
            if lp_on:
                dpos += (xs[t] - pos) * cut
                dpos *= damp
            else:
                pos = xs[t]
                dpos = 0.0
            pos += dpos
            hp += pos - old
            hp *= gi
            out[t] = hp
    return np.array(out)


def _filters(x, pl, c):
    if pl.lp_dc != 1.0 or pl.hp_dc != 1.0:
        return _filter_loop(x, pl, c)
    cut = min(max(pl.lp_c0, 0.0), 0.1)                          # nothing moves: two fixed filters
    g = 1.0 - min(max(pl.hp_c0, 0.00001), 0.1)
    d = pl.lp_damp
    y = np.empty(len(x))
    edges = [0] + [8 * r for r in c.resets if r > 0] + [len(x)]
    for a, b in zip(edges[:-1], edges[1:]):                     # Bfxr2 empties the filters at each repeat
        seg = x[a:b]
        if pl.lp_on:
            seg = signal.lfilter([d * cut], [1.0, -(1.0 + d - d * cut), d], seg)
        y[a:b] = signal.lfilter([g, -g], [1.0, -g], seg)
    return y


def _fast(pl, c, rng):
    n = c.n
    white, pink = _noise(pl, rng, True)
    start, wbefore, odd_i, odd_rows, odd_flags = _phases(c.pt)
    raw = np.empty((n, 8))
    steps = np.arange(1, 9, dtype=np.int64)
    for a in range(0, n, _CHUNK):
        b = min(n, a + _CHUNK)
        P = c.pt[a:b, None]
        sub = start[a:b, None] + steps
        wrapped = sub >= P
        sub = np.where(wrapped, sub - P, sub)
        wc = wbefore[a:b, None] + wrapped
        m = (odd_i >= a) & (odd_i < b)
        if m.any():
            sub[odd_i[m] - a] = odd_rows[m]
            wc[odd_i[m] - a] = wbefore[odd_i[m], None] + np.cumsum(odd_flags[m], axis=1)
        duty = c.duty[a:b, None] if pl.square else None
        raw[a:b] = _osc(pl, sub, P, duty, wc, white, pink)
    x = raw.reshape(-1)
    if pl.filters:
        x = _filters(x, pl, c)
    if pl.flanger:
        src = np.arange(8 * n) - np.repeat(c.fint % 1024, 8)   # the 1024-step ring buffer, read fint steps back
        x = x + np.where(src >= 0, x[np.maximum(src, 0)], 0.0)
    x = x.reshape(n, 8)
    ss = x[:, 0].copy()
    for j in range(1, 8):                                       # the same order of additions as Bfxr
        ss += x[:, j]
    ss = np.clip(ss, -8.0, 8.0)
    env = _envelope(pl, n)
    idx = _crush_index(pl, n, c.resets)
    if pl.b2:
        ss = np.where(idx >= 0, ss[np.maximum(idx, 0)], 0.0)
        s = pl.volume * env * ss * 0.125
    else:
        s = pl.volume * env * ss * 0.125
        s = np.where(idx >= 0, s[np.maximum(idx, 0)], 0.0)
    return np.sign(s) * np.abs(s) ** pl.comp


# ---------------------------------------------------------------- the same thing one step at a time, as Bfxr writes it
def _slow(pl, c, rng):
    """The literal port of the inner loop, used to check _fast. About a hundred times slower."""
    white, pink = _noise(pl, rng, False)
    wbuf = white.tab[0].tolist() if white else None
    pbuf = pink.tab[0].tolist() if pink else None
    wave, K, falloff = pl.wave, pl.K, pl.falloff
    state = 1 << 14
    bit = 0.0
    tap = 1 if wave == "bitnoise" else 3
    table = _TABLES[wave].tolist() if wave in _TABLES else None
    phase = 0
    lp_pos = lp_d = hp_pos = 0.0
    lp_c = pl.lp_c0
    fbuf, fpos = [0.0] * 1024, 0
    env_t, env_len, stage = 0.0, pl.L0, 0
    cr_phase, cr_last, cr_freq = 0.0, 0.0, pl.crush0
    resets = set(c.resets)
    out = []

    def fsin(pos):
        pos = (pos - 1.0) * 6.28318531 if pos > 0.5 else pos * 6.28318531
        t = 1.27323954 * pos + .405284735 * pos * pos if pos < 0 else 1.27323954 * pos - 0.405284735 * pos * pos
        return .225 * (t * -t - t) + t if t < 0 else .225 * (t * t - t) + t

    for i in range(c.n):
        if i in resets:
            lp_pos = lp_d = hp_pos = 0.0
            lp_c = pl.lp_c0
            cr_freq = pl.crush0
        P = int(c.pt[i])
        duty = float(c.duty[i]) if pl.square else pl.duty0
        env_t += 1
        if env_t > env_len:
            env_t = 0.0
            stage += 1
            if stage == 1:
                env_len = pl.L1
            elif stage == 2:
                env_len = pl.L2
        if stage == 0:
            vol = env_t * (1.0 / pl.L0)
        elif stage == 1:
            vol = 1.0 + (1.0 - env_t * (1.0 / pl.L1)) * 2.0 * pl.punch
        elif stage == 2:
            vol = 1.0 - env_t * (1.0 / pl.L2)
        else:
            vol = 0.0
        ss = 0.0
        for _ in range(8):
            phase += 1
            if phase >= P:
                phase -= P
                if wave == "white":
                    wbuf = white.draw(1)[0].tolist()
                elif wave == "pink":
                    pbuf = pink.draw(1)[0].tolist()
                elif wave in ("bitnoise", "buzz"):
                    fb = ((state >> tap) & 1) ^ (state & 1)
                    state = (state >> 1) | (fb << 14)
                    bit = (~state & 1) - 0.5
            sample = 0.0
            strength = 1.0
            for k in range(K + 1):
                tp = (phase * (k + 1)) % P
                w = _HOLO[(phase // 4) % 10] if wave == "holo" else wave
                if w == "square":
                    v = 0.5 if tp / P < duty else -0.5
                elif w == "saw":
                    v = 1.0 - (tp / P) * 2.0
                elif w == "sine":
                    v = fsin(tp / P)
                elif w == "white":
                    v = wbuf[int(tp * 32 / P) % 32]
                elif w == "triangle":
                    v = abs(1 - (tp / P) * 2) - 1
                elif w == "pink":
                    v = pbuf[int(tp * 32 / P) % 32]
                elif w == "tan":
                    v = math.tan(math.pi * tp / P)
                elif w == "whistle":
                    v = 0.75 * fsin(tp / P) + 0.25 * fsin(((tp * 20) % P) / P)
                elif w == "breaker":
                    amp = tp / P
                    v = abs(1 - amp * amp * 2) - 1
                elif w in ("bitnoise", "buzz"):
                    v = bit
                elif w is None:
                    v = 0.0
                else:
                    v = table[int(tp * 256 / P) % 256]
                sample += strength * v
                strength *= (1 - falloff)
            if pl.filters:
                old = lp_pos
                lp_c *= pl.lp_dc
                if lp_c < 0.0:
                    lp_c = 0.0
                elif lp_c > 0.1:
                    lp_c = 0.1
                if pl.lp_on:
                    lp_d += (sample - lp_pos) * lp_c
                    lp_d *= pl.lp_damp
                else:
                    lp_pos = sample
                    lp_d = 0.0
                lp_pos += lp_d
                hp_pos += lp_pos - old
                hp_pos *= 1.0 - float(c.hcut[i])
                sample = hp_pos
            if pl.flanger:
                fbuf[fpos & 1023] = sample
                sample += fbuf[(fpos - int(c.fint[i]) + 1024) & 1023]
                fpos = (fpos + 1) & 1023
            ss += sample
        ss = 8.0 if ss > 8.0 else (-8.0 if ss < -8.0 else ss)
        if not pl.b2:
            ss = pl.volume * vol * ss * 0.125
        cr_phase += cr_freq
        if cr_phase > 1:
            cr_phase = 0.0
            cr_last = ss
        if pl.b2:
            cr_freq = max(min(cr_freq + (1 + math.sqrt(cr_freq) * (50 * cr_freq - 1)) * pl.crush_sw, 1), 0.00001)
        else:
            cr_freq = max(min(cr_freq + pl.crush_sw, 1), 0)
        ss = cr_last
        if pl.b2:
            ss = pl.volume * vol * ss * 0.125
        out.append(math.pow(ss, pl.comp) if ss > 0 else -math.pow(-ss, pl.comp))
    return np.array(out, dtype=float)


# ---------------------------------------------------------------- the generator
def _render(rng, params, fast=True):
    pl = _Plan(_full(params))
    c = _control(pl)
    s = (_fast if fast else _slow)(pl, c, rng) if c.n else np.zeros(0)
    if not pl.b2:                                              # Bfxr: silence from the frequency cutoff to the end of the envelope
        return np.concatenate([s, np.zeros(pl.nout - len(s))])
    loud = np.nonzero(np.abs(s) > 0.2e-2)[0]                   # Bfxr2: cut at the frequency cutoff, then drop the silent end
    last = int(loud[-1]) if len(loud) else -1
    s = s[:pl.nout]
    if last < len(s) - 1:
        s = s[:max(last, 10) + 1]
    return np.clip(s, -1.0, 1.0).astype(np.float32).astype(float)


def native(rng, **params):
    """The sound as Bfxr computes it: mono floats at 44100 Hz, sample for sample (noise aside: Bfxr's is unseeded)."""
    return _render(rng, params)


def sound(rng, **params):
    """A Bfxr sound, mono, at 48000 Hz. Parameters are those in PARAMS; anything left out is at the engine's default.

    rng is a numpy Generator; only the noise waves (white, pink, holo) draw from it. Values outside Bfxr's slider
    ranges are used as given. An unknown name is an error."""
    x = _render(rng, params)
    if len(x) == 0:
        return x
    return signal.resample_poly(x, SR // 300, NATIVE_SR // 300)       # 160/147


def dc_free(x):
    """A Bfxr sound ready to save: its DC offset removed and nothing else. Several Bfxr sounds sit well off zero, which
    thumps where an editor cuts them; the edges stay as abrupt as Bfxr makes them, on purpose."""
    return d.finish(x, fade_in=0, fade_out=0, tail_db=None)


# ---------------------------------------------------------------- Bfxr's buttons
class _Sound:
    """A parameter set being built the way Bfxr's buttons build one: values are clamped to the slider's range and
    locked parameters keep the value they had."""

    def __init__(self, engine, rng, base=None, locked=(), reset=True):
        self.engine, self.r, self.locked = _engine(engine), rng.random, set(locked)
        bad = self.locked - set(NAMES)
        if bad:
            raise ValueError(f"locked: unknown parameter(s) {sorted(bad)}")
        base = _full({**(base or {}), "engine": engine})
        self.p = defaults(engine) if reset else dict(base)
        for k in self.locked:
            self.p[k] = base[k]

    def __getitem__(self, k):
        return self.p[k]

    def set(self, k, v, check=True):
        if check and k in self.locked:
            return
        _, lo, hi = spec(k, self.engine)
        self.p[k] = min(max(float(v), float(lo)), float(hi))

    @property
    def wave(self):
        ids = WAVE_IDS[self.engine]
        return ids.index(self.p["wave"]) if self.p["wave"] in ids else -1

    def set_wave(self, i, check=True):
        if not (check and "wave" in self.locked):
            self.p["wave"] = WAVE_IDS[self.engine][int(i)]


def _pickup(s):
    r = s.r
    s.set("frequency", 0.4 + r() * 0.5)
    s.set("sustain", r() * 0.1)
    s.set("decay", 0.1 + r() * 0.4)
    s.set("punch", 0.3 + r() * 0.3)
    if r() < 0.5:
        s.set("jump1_onset", 0.5 + r() * 0.2)
        cnum = int(r() * 7) + 1
        cden = cnum + int(r() * 7) + 2
        s.set("jump1_amount", cnum / cden)


def _laser(s):
    r = s.r
    s.set_wave(int(r() * 3))
    if s.wave == 2:
        r()                                    # Bfxr's test here ends in ", true", so the redraw below always happens
    s.set_wave(int(r() * 2))
    s.set("frequency", 0.5 + r() * 0.5)
    s.set("min_frequency", s["frequency"] - 0.2 - r() * 0.6)
    if s["min_frequency"] < 0.2:
        s.set("min_frequency", 0.2)
    s.set("slide", -0.15 - r() * 0.2)
    if r() < 0.33:
        s.set("frequency", r() * 0.6)
        s.set("min_frequency", r() * 0.1)
        s.set("slide", -0.35 - r() * 0.3)
    _laser_tail(s)


def _laser_tail(s):
    r = s.r
    if r() < 0.5:
        s.set("duty", r() * 0.5)
        s.set("duty_sweep", r() * 0.2)
    else:
        s.set("duty", 0.4 + r() * 0.5)
        s.set("duty_sweep", -r() * 0.7)
    s.set("sustain", 0.1 + r() * 0.2)
    s.set("decay", r() * 0.4)
    if r() < 0.5:
        s.set("punch", r() * 0.3)
    if r() < 0.33:
        s.set("flanger_offset", r() * 0.2)
        s.set("flanger_sweep", -r() * 0.2)
    if r() < 0.5:
        s.set("highpass", r() * 0.3)


def _explosion(s):
    r = s.r
    s.set_wave(3 if r() < 0.5 else 9)
    if r() < 0.5:
        s.set("frequency", 0.1 + r() * 0.4)
        s.set("slide", -0.1 + r() * 0.4)
    else:
        s.set("frequency", 0.2 + r() * 0.7)
        s.set("slide", -0.2 - r() * 0.2)
    s.set("frequency", s["frequency"] * s["frequency"])
    if r() < 0.2:
        s.set("slide", 0.0)
    if r() < 0.33:
        s.set("repeat", 0.3 + r() * 0.5)
    s.set("sustain", 0.1 + r() * 0.3)
    s.set("decay", r() * 0.5)
    s.set("punch", 0.2 + r() * 0.6)
    if r() < 0.5:
        s.set("flanger_offset", -0.3 + r() * 0.9)
        s.set("flanger_sweep", -r() * 0.3)
    if r() < 0.33:
        s.set("jump1_onset", 0.6 + r() * 0.3)
        s.set("jump1_amount", 0.8 - r() * 1.6)


def _powerup(s):
    r = s.r
    if r() < 0.5:
        s.set_wave(1)
    else:
        s.set("duty", r() * 0.6)
    if r() < 0.5:
        s.set("frequency", 0.2 + r() * 0.3)
        s.set("slide", 0.1 + r() * 0.4)
        s.set("repeat", 0.4 + r() * 0.4)
    else:
        s.set("frequency", 0.2 + r() * 0.3)
        s.set("slide", 0.05 + r() * 0.2)
        if r() < 0.5:
            s.set("vibrato_depth", r() * 0.7)
            s.set("vibrato_speed", r() * 0.6)
    s.set("sustain", r() * 0.4)
    s.set("decay", 0.1 + r() * 0.4)


def _hit_tail(s):
    r = s.r
    s.set("frequency", 0.2 + r() * 0.6)
    s.set("slide", -0.3 - r() * 0.4)
    s.set("sustain", r() * 0.1)
    s.set("decay", 0.1 + r() * 0.2)
    if r() < 0.5:
        s.set("highpass", r() * 0.3)


def _hit(s):
    s.set_wave(int(s.r() * 4))
    if s.wave == 2:
        s.set_wave(3)
    elif s.wave == 3:
        s.set_wave(9)
    elif s.wave == 0:
        s.set("duty", s.r() * 0.6, check=False)
    _hit_tail(s)


def _jump_tail(s):
    r = s.r
    s.set("duty", r() * 0.6)
    s.set("frequency", 0.3 + r() * 0.3)
    s.set("slide", 0.1 + r() * 0.2)
    s.set("sustain", 0.1 + r() * 0.3)
    s.set("decay", 0.1 + r() * 0.2)
    if r() < 0.5:
        s.set("highpass", r() * 0.3)
    if r() < 0.5:
        s.set("lowpass", 1.0 - r() * 0.6)


def _jump(s):
    s.set_wave(0)
    _jump_tail(s)


def _blip_tail(s):
    r = s.r
    if s.wave == 0:
        s.set("duty", r() * 0.6)
    s.set("frequency", 0.2 + r() * 0.4)
    s.set("sustain", 0.1 + r() * 0.1)
    s.set("decay", r() * 0.2)
    s.set("highpass", 0.1)


def _blip(s):
    s.set_wave(int(s.r() * 2))
    _blip_tail(s)


# Bfxr2's Pickup/Coin button is two templates (js/synths/templates.js), not code: each parameter is drawn between the
# listed bounds, the wave from the listed numbers. Everything not listed here is at its default.
_COIN = {"sustain": (0.016874472672728978, 0.10333), "punch": (0.30333, 0.60333), "decay": (0.16312552732727104, 0.50333),
         "frequency": (0.4, 0.9)}
_COIN2 = {**_COIN, "slide": (0, 0.05333), "delta_slide": (0, 0.09333), "jump1_amount": (0.34667, 0.38667),
          "jump1_onset": (0.29333, 0.32667)}
_COIN2_WAVES = (0, 2, 4, 1, 7, 11, 5, 10)


def _pickup2(s):
    r = s.r
    second = not r() * 2 <= 1
    bounds = _COIN2 if second else _COIN
    for k in _NEW_ORDER:                       # one draw per parameter, in the template's order, as Bfxr2 does
        if k == "wave":
            s.set_wave(_COIN2_WAVES[int(r() * len(_COIN2_WAVES))] if second else 0 * int(r()))
        else:
            lo, hi = bounds.get(k, (spec(k, "bfxr2")[0],) * 2)
            s.set(k, r() * (hi - lo) + lo)


def _laser2(s):
    r = s.r
    s.set_wave(int(r() * 3))
    if s.wave == 2 and r() < 0.5:
        s.set_wave(int(r() * 2))
    if r() < 0.33:
        s.set("frequency", 0.1 + r() * 0.5)
        s.set("min_frequency", r() * 0.1)
        s.set("slide", -0.35 - r() * 0.3)
    else:
        s.set("frequency", 0.5 + r() * 0.5)
        s.set("min_frequency", s["frequency"] - 0.2 - r() * 0.6)
        if s["min_frequency"] < 0.2:
            s.set("min_frequency", 0.2)
        s.set("slide", -0.15 - r() * 0.2)
    if s["frequency"] < 0.15:
        s.set("min_frequency", 0)
        s.set("slide", -0.1 - r() * 0.1)
    _laser_tail(s)


def _pick_wave(s, *names):
    s.set_wave(WAVE_IDS["bfxr2"].index(names[int(s.r() * len(names))]))


def _hit2(s):
    _pick_wave(s, "white", "bitnoise", "saw", "square", "voice")
    if s.wave == 0:
        s.set("duty", s.r() * 0.6, check=False)
    _hit_tail(s)


def _jump2(s):
    _pick_wave(s, "square", "saw", "fmsyn")
    _jump_tail(s)


def _blip2(s):
    _pick_wave(s, "square", "saw", "fmsyn", "whistle")
    _blip_tail(s)


def _button(engine, body, reset=True):
    def make(rng, base=None, locked=("volume",)):
        s = _Sound(engine, rng, base, locked, reset)
        body(s)
        return s.p
    return make


# name -> function(rng, base=None, locked=("volume",)) -> params. `locked` names keep their value from `base`, like Bfxr's padlocks.
PRESETS = {"pickup": _button("bfxr", _pickup), "laser": _button("bfxr", _laser), "explosion": _button("bfxr", _explosion),
           "powerup": _button("bfxr", _powerup), "hit": _button("bfxr", _hit), "jump": _button("bfxr", _jump),
           "blip": _button("bfxr", _blip)}
PRESETS_BFXR2 = {"pickup": _button("bfxr2", _pickup2, reset=False), "laser": _button("bfxr2", _laser2),
                 "explosion": _button("bfxr2", _explosion), "powerup": _button("bfxr2", _powerup), "hit": _button("bfxr2", _hit2),
                 "jump": _button("bfxr2", _jump2), "blip": _button("bfxr2", _blip2)}

_POWER = {"attack": 4, "sustain": 2, "punch": 2, "harmonics": 3, "harmonics_falloff": 0.25, "vibrato_depth": 3, "duty_sweep": 3,
          "flanger_offset": 3, "flanger_sweep": 3, "lowpass": 0.3, "highpass": 5, "crush": 4, "crush_sweep": 5}
_POWER2 = {"attack": 4, "sustain": 2, "punch": 2, "harmonics": 3, "harmonics_falloff": 2, "vibrato_depth": 3, "duty_sweep": 3,
           "flanger_offset": 3, "flanger_sweep": 3, "lowpass": 3, "highpass": 5, "crush": 4, "crush_sweep": 5, "delta_slide": 7,
           "frequency": 4}


def _rectify2(s):
    """Bfxr2's tidy-up after Randomize and Mutate. It redraws the frequency and the punch every time."""
    r = s.r
    centre = 0.22 if s.p["wave"] == "voice" else 0.3
    if r() < 0.5:
        s.set("frequency", centre + r() ** 2 * (0.6 - centre))
    else:
        s.set("frequency", centre - r() ** 2 * centre)
    if not {"sustain", "decay"} & s.locked and s["attack"] + s["sustain"] + s["decay"] < 0.2:
        s.set("sustain", 0.2 + r() * 0.3, check=False)
        s.set("decay", 0.2 + r() * 0.3, check=False)
    x = r() * r()
    s.set("punch", x * x)
    if (s["frequency"] > 0.7 and s["slide"] > 0.2) or (s["frequency"] < 0.2 and s["slide"] < -0.05):
        s.set("slide", -s["slide"])
    if s["lowpass"] < 0.1 and s["lowpass_sweep"] < 0:
        s.set("lowpass_sweep", -s["lowpass_sweep"] + 0.2)
    if s.wave != 0:
        s.set("duty", 0.0)
        s.set("duty_sweep", 0.0)
    elif s["duty"] > 0.7 and r() < 0.5:
        s.set("duty_sweep", -r() * 0.5)


def randomize(rng, base=None, locked=("volume",), engine=None):
    """The Randomize button: every unlocked parameter redrawn, with Bfxr's weighting and its few sanity rules."""
    engine = engine or (base or {}).get("engine", "bfxr")
    s = _Sound(engine, rng, base, locked, reset=False)
    r, free = s.r, lambda k: k not in s.locked
    if engine == "bfxr2":
        for k in _NEW_ORDER:
            if not free(k):
                continue
            x = r()
            if k in _POWER2:
                x = x ** _POWER2[k]
            above = r() < 0.5
            if k == "wave":
                continue                       # drawn, then replaced below
            dflt, lo, hi = spec(k, engine)
            above = True if lo == dflt else (False if hi == dflt else above)
            s.p[k] = dflt + (hi - dflt) * x if above else dflt - (dflt - lo) * x
        if free("wave"):
            s.set_wave(min(max(math.ceil(r() * 11) - 1, 0), 10), check=False)     # 11 equal weights: Voice is never drawn
        if r() < 0.5:
            s.set("repeat", 0)
        s.set("min_frequency", 0)
        s.set("compression", 0)
        _rectify2(s)
        return s.p
    for k in _OLD_ORDER:
        if free(k):
            x = r()
            if k in _POWER:
                x = x ** _POWER[k]
            if k != "wave":
                _, lo, hi = spec(k, engine)
                s.p[k] = lo + (hi - lo) * x
    if free("wave"):
        s.set_wave(min(max(math.ceil(r() * 12) - 1, 0), 11), check=False)         # 12 equal weights
    if free("repeat") and r() < 0.5:
        s.set("repeat", 0)
    if free("slide"):
        s.set("slide", (r() * 2 - 1) ** 5)
    if free("delta_slide"):
        s.set("delta_slide", (r() * 2 - 1) ** 3)
    s.set("min_frequency", 0)
    if free("frequency"):
        s.set("frequency", (r() * 2 - 1) ** 2 if r() < 0.5 else (r() * 0.5) ** 3 + 0.5)
    if free("sustain") and free("decay") and s["attack"] + s["sustain"] + s["decay"] < 0.2:
        s.set("sustain", 0.2 + r() * 0.3)
        s.set("decay", 0.2 + r() * 0.3)
    if free("slide") and ((s["frequency"] > 0.7 and s["slide"] > 0.2) or (s["frequency"] < 0.2 and s["slide"] < -0.05)):
        s.set("slide", -s["slide"])
    if free("lowpass_sweep") and s["lowpass"] < 0.1 and s["lowpass_sweep"] < -0.05:
        s.set("lowpass_sweep", -s["lowpass_sweep"])
    return s.p


def mutate(params, rng, amount=0.05, locked=("volume",)):
    """The Mutation button: each unlocked parameter has an even chance of moving by up to +-amount of its range.

    Bfxr: the wave's number moves too, so a mutation can step the wave down by one (sine 2 becomes saw 1).
    Bfxr2: one time in ten it only changes the wave; otherwise it moves the sliders, then redraws frequency and punch."""
    s = _Sound(params.get("engine", "bfxr"), rng, params, locked, reset=False)
    r = s.r
    if s.engine == "bfxr2":
        if r() < 0.1:
            s.set_wave((s.wave + int(r() * 11)) % 12)
            return s.p
        for k in _NEW_ORDER:
            if r() < 0.5 or k == "wave":
                continue
            _, lo, hi = spec(k, s.engine)
            s.set(k, s[k] + (r() - 0.5) * 2 * amount * (hi - lo))
        _rectify2(s)
        return s.p
    for k in _OLD_ORDER:
        if k in s.locked or not r() < 0.5:
            continue
        step = r() * amount * 2 - amount
        if k == "wave":
            if s.wave >= 0:
                s.set_wave(int(min(max(s.wave + step, 0), 11.9999)), check=False)
        else:
            s.set(k, s[k] + step, check=False)
    return s.p


# ---------------------------------------------------------------- Bfxr's text formats
def _to4dp(v):
    """Bfxr's number format: nothing at all for values under 0.0001, else cut (not rounded) to 4 decimals."""
    if -0.0001 < v < 0.0001:
        return ""
    if v == int(v):
        return str(int(v))
    whole, frac = format(v, ".17f").rstrip("0").split(".") if "e" in repr(v) else repr(float(v)).split(".")
    out = whole + "." + frac[:4]
    while out.endswith("0"):
        out = out[:-1]
    return out


def _wave_id(p, engine):
    name = _wave_name(p["wave"], engine)
    if name not in WAVE_IDS[engine]:
        other = "Bfxr2" if engine == "bfxr" else "the classic Bfxr"
        raise ValueError(f"{engine} has no {name!r} wave (it belongs to {other}), so it cannot be written in its format")
    return WAVE_IDS[engine].index(name)


def to_bfxr(params, locked=("volume",), name="chip"):
    """The text Bfxr itself would give for this sound.

    engine 'bfxr': the Copy button's string, 32 values in Bfxr's order and then the names of the locked parameters
    (Bfxr always locks the volume). Values are cut to 4 decimals, as Bfxr cuts them.
    engine 'bfxr2': the JSON of a .bfxr file, at full precision."""
    p = _full(params)
    engine = p["engine"]
    if engine == "bfxr2":
        body = {_NEW_NAME[k]: (_wave_id(p, engine) if k == "wave" else p[k]) for k in _NEW_ORDER}
        return json.dumps({"synth_type": "Bfxr", "version": "1.0.4", "file_name": name, "params": body})
    vals = [str(_wave_id(p, engine)) if k == "wave" else _to4dp(p[k]) for k in _OLD_ORDER]
    return ",".join(vals + [_OLD_NAME[k] for k in locked])


def from_bfxr(text, with_locked=False):
    """Read a sound out of Bfxr: the classic Copy string, a Bfxr2 .bfxr file (JSON) or a Bfxr2 link string ('Bfxr~name~...').

    Returns the full parameter dict for `sound` (with 'engine' set); with_locked=True returns (params, locked names).
    Values are taken as written, not clamped."""
    text = text.strip()
    if text.startswith("{"):
        data = json.loads(text)
        if data.get("synth_type", "Bfxr") != "Bfxr":
            raise ValueError(f"this is a {data['synth_type']} sound; chip only plays the Bfxr tab of Bfxr2")
        body = data.get("params", data)
        if not isinstance(body, dict):
            raise ValueError("the .bfxr text has no 'params' object")
        bad = [k for k in body if k not in _NEW]
        if bad:
            raise ValueError(f"not Bfxr2 parameter names: {bad}")
        out = _full({"engine": "bfxr2", **{_NEW[k]: v for k, v in body.items()}})
        return (out, ()) if with_locked else out
    if text.startswith("Bfxr~"):
        parts = text.split("~")[2:]
        keys = sorted(_NEW)                                    # the link holds the values in the sorted order of Bfxr2's names
        if len(parts) != len(keys):
            raise ValueError(f"a Bfxr2 link for the Bfxr tab holds {len(keys)} values; this one has {len(parts)}")
        out = _full({"engine": "bfxr2", **{_NEW[k]: float(v) for k, v in zip(keys, parts)}})
        return (out, ()) if with_locked else out
    parts = [v.strip() for v in text.split(",")]
    if len(parts) < len(_OLD_ORDER):
        hint = " (24 values is the older as3sfxr format, which Bfxr does not read either)" if len(parts) == 24 else ""
        raise ValueError(f"a Bfxr string holds {len(_OLD_ORDER)} values; this one has {len(parts)}{hint}")
    try:
        vals = [float(v) if v else 0.0 for v in parts[:len(_OLD_ORDER)]]
    except ValueError:
        raise ValueError("this is not a Bfxr string: the first 32 fields must be numbers or empty") from None
    out = _full({"engine": "bfxr", **dict(zip(_OLD_ORDER, vals))})
    locked = tuple(_OLD.get(k, k) for k in parts[len(_OLD_ORDER):] if k)
    return (out, locked) if with_locked else out


def quantize(params):
    """The sound as it comes back after a trip through Bfxr's text: full names, and (classic engine) 4-decimal values."""
    return from_bfxr(to_bfxr(params))


# ---------------------------------------------------------------- Bfxr's Mixer tab
def mix_native(rng, tracks, volume=1.0):
    """Bfxr's mixer at 44100 Hz. tracks: dicts with 'params' and optionally 'onset', 'volume', 'reverse'.

    onset is in Bfxr's unit, half-seconds (1.0 starts the track 0.5 s in). A reversed track is turned round together
    with the silence Bfxr pads short sounds with (up to 3072 samples), so it starts late, as it does there."""
    parts = []
    for tr in tracks:
        bad = set(tr) - {"params", "onset", "volume", "reverse"}
        if bad or "params" not in tr:
            raise ValueError(f"a mixer track is a dict with 'params' and optionally 'onset', 'volume', 'reverse'; got {sorted(tr)}")
        x = _render(rng, tr["params"])
        if tr["params"].get("engine", "bfxr") == "bfxr" and len(x) < 3072:
            x = np.concatenate([x, np.zeros(3072 - len(x))])
        if tr.get("reverse", False):
            x = x[::-1]
        if tr.get("onset", 0.0) < 0:
            raise ValueError("a mixer track cannot start before zero")
        parts.append(np.concatenate([np.zeros(int(tr.get("onset", 0.0) * NATIVE_SR / 2)), x * tr.get("volume", 1.0)]))
    out = np.zeros(max((len(x) for x in parts), default=0))
    for x in parts:
        out[:len(x)] += x
    return out * volume


def mix(rng, tracks, volume=1.0):
    """Bfxr's Mixer tab: several sounds layered, each with its own start time, level and direction. Mono, 48000 Hz."""
    x = mix_native(rng, tracks, volume)
    return signal.resample_poly(x, SR // 300, NATIVE_SR // 300) if len(x) else x


def from_bfxr_mix(text):
    """Read the string Bfxr's Copy button gives on the Mixer tab: (tracks for `mix`, mixer volume). Empty slots are dropped."""
    parts = text.strip().split(">")
    if len(parts) < 3:
        raise ValueError("this is not a Bfxr mixer string (id>volume>track>track...)")
    tracks = []
    for tr in parts[2:]:
        f = tr.split("|")
        if len(f) != 5:
            raise ValueError(f"a mixer track holds 5 fields separated by '|'; this one has {len(f)}")
        if f[1]:
            tracks.append({"params": from_bfxr(f[1]), "onset": float(f[2]), "volume": float(f[3]), "reverse": f[4] != "false"})
    return tracks, float(parts[1])


# ---------------------------------------------------------------- the `chip` recipe
LEVELS.update({"chip": -22.0})
BUTTONS = ("pickup", "laser", "explosion", "powerup", "hit", "jump", "blip", "random")


def _described(k):
    """A Bfxr parameter as a recipe parameter. Unset (None) means the engine's default, or the button's or the paste's
    value: a real default would make a value the caller set on purpose look the same as one left alone."""
    dflt, lo, hi, what = PARAMS[k]
    two = BFXR2_PARAMS.get(k, (dflt, lo, hi))
    unset = f"{dflt}" if two[0] == dflt else f"{dflt} ({two[0]} on the bfxr2 engine)"
    slider = f" Bfxr's slider runs {lo} to {hi}{f' ({two[1]} to {two[2]} on bfxr2)' if two[1:] != (lo, hi) else ''}." \
        if lo is not None and k != "wave" else ""
    return None, f"{what}{slider} Unset: {unset}, or the value preset= or paste= gives."


def _value(k, v):
    """A command-line value as Bfxr takes it: the engine and a wave by name, a wave or anything else as a number."""
    if k == "engine":
        return v
    if k == "wave":
        return int(v) if v.strip().isdigit() else v
    try:
        return float(v)
    except ValueError:
        raise ValueError(f"chip: {k}={v} is not a number") from None


def _press(button, engine, rng):
    """One press of a Bfxr button, as Bfxr would hold it after a copy and paste (classic values cut to 4 decimals)."""
    if button == "random":
        return quantize(randomize(rng, engine=engine))
    book = PRESETS_BFXR2 if engine == "bfxr2" else PRESETS
    if button not in book:
        raise ValueError(f"chip: preset={button} is not a Bfxr button; the buttons are {', '.join(BUTTONS)}")
    return quantize(book[button](rng))


@recipe("retro", "Bfxr, the retro sound-effect maker, in full: every wave, envelope, slide, pitch jump, filter and crush it has, "
                 "from the same numbers.",
        "8-bit and retro game sounds made the way Bfxr makes them. Start from one of its buttons (preset=laser; the seed is the "
        "press, so --variations gives new ones), paste a sound copied out of Bfxr (paste=), or set the parameters; anything set "
        "replaces the button's or the paste's value. The edges are as abrupt as Bfxr's, on purpose, with the DC offset removed. "
        "Heard and kept sounds made with it are presets: `list --sound chip_laser` and the like.",
        preset=("", "start from a Bfxr button: pickup, laser, explosion, powerup, hit, jump, blip, or random (the Randomize "
                    "button). With engine=bfxr2, Bfxr2's own buttons"),
        paste=("", "a sound copied out of Bfxr: the classic Copy string ('0,0.5,,0.2,...'), the text of a Bfxr2 .bfxr file, or a "
                   "Bfxr2 link ('Bfxr~name~...')"),
        **{k: _described(k) for k in ("engine",) + NAMES})
def chip(rng, preset, paste, **given):
    given = {k: _value(k, v) for k, v in given.items() if v is not None}
    if preset and paste:
        raise ValueError("chip: give preset= or paste=, not both")
    base = from_bfxr(paste) if paste else _press(preset, given.get("engine", "bfxr"), rng) if preset else {}
    x = sound(rng, **{**base, **given})
    if not np.any(x):
        raise ValueError("chip: these settings make silence, in Bfxr too (for example a slide that starts below min_frequency); "
                         "change them, or with preset= try another --seed")
    return dc_free(x)


# ---------------------------------------------------------------- checks (uv run scripts/sfx_bfxr.py)
def _fundamental(x, sr):
    """The strongest frequency in x, by FFT with a Hann window and a parabola through the peak."""
    spec_ = np.abs(np.fft.rfft(x * np.hanning(len(x)), 1 << 20))
    k = int(np.argmax(spec_[8:])) + 8
    a, b, c = np.log(spec_[k - 1:k + 2] + 1e-30)
    return (k + 0.5 * (a - c) / (a - 2 * b + c)) * sr / (1 << 20)


def _selftest():
    import hashlib
    import time

    def digest(x):
        return hashlib.sha256(np.asarray(x, dtype="<f8").tobytes()).hexdigest()[:16]
    print("1. fast render against the literal sample-by-sample port (same parameters, same seed)")
    worst, count, rng = 0.0, 0, np.random.default_rng(2026)
    cases = []
    for engine in ("bfxr", "bfxr2"):
        for w in WAVES:                                         # every wave, default settings, short
            cases.append({"engine": engine, "wave": w, "sustain": 0.1, "decay": 0.12})
        book = PRESETS if engine == "bfxr" else PRESETS_BFXR2
        for name in book:
            for _ in range(4):
                cases.append(book[name](rng))
        for _ in range(40):                                     # the Randomize button, cut short so the slow port finishes
            p = randomize(rng, engine=engine)
            p.update(attack=p["attack"] * 0.3, sustain=p["sustain"] * 0.35, decay=p["decay"] * 0.35)
            cases.append(p)
        for _ in range(12):                                     # beyond the sliders
            p = randomize(rng, engine=engine)
            p.update(attack=0.02, sustain=0.12, decay=0.1, frequency=rng.uniform(0.9, 1.6), slide=rng.uniform(-1.5, 1.5),
                     vibrato_depth=rng.uniform(0, 2.5), repeat=rng.uniform(0, 1.0), jump1_amount=rng.uniform(-1.4, 1.4))
            cases.append(p)
    for p in cases:
        a = _render(np.random.default_rng(5), p, fast=True)
        b = _render(np.random.default_rng(5), p, fast=False)
        assert a.shape == b.shape, (a.shape, b.shape, p)
        err = float(np.max(np.abs(a - b) / (1.0 + np.abs(b)))) if len(a) else 0.0
        assert err < 1e-9, (err, p)
        worst, count = max(worst, err), count + 1
    print(f"   {count} sounds, both engines, every wave: largest difference {worst:.2e} (relative to 1 + |sample|)")

    print("2. pitch of a plain square against Bfxr's formula 352800 / int(100 / (f^2 + 0.001))")
    for f in (0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0):
        p = dict(wave="square", frequency=f, sustain=0.7, decay=0.05, compression=0.0)
        want = frequency_to_hz(f)
        n44 = _render(None, p)
        got44 = _fundamental(n44[2000:int(0.49 * 100000)], NATIVE_SR)
        x48 = sound(None, **p)
        got48 = _fundamental(x48[2200:int(0.49 * 100000 * 160 / 147)], SR)
        print(f"   frequency {f:<4} period {max(8, int(100 / (f * f + 0.001))):>5}  formula {want:9.3f} Hz   "
              f"measured {got44:9.3f} Hz at 44100, {got48:9.3f} Hz at 48000   ({1200 * math.log2(got48 / want):+.2f} cents)")
        assert abs(1200 * math.log2(got48 / want)) < 1.0 and abs(1200 * math.log2(got44 / want)) < 1.0
    f = hz_to_frequency(440.0)
    print(f"   hz_to_frequency(440) = {f:.6f} -> {frequency_to_hz(f):.3f} Hz (the nearest whole period)")

    print("3. length against the envelope formula int(a^2 x 100000 + s^2 x 100000 + d^2 x 100000 + 10) samples at 44100")
    for a, s, dk in ((0, 0.3, 0.4), (0.1, 0.2, 0.3), (0, 0.05, 0.05), (0.5, 0.5, 0.5), (1, 1, 1), (0, 0, 0.1)):
        p = dict(attack=a, sustain=s, decay=dk)
        s2 = max(s, 0.01)
        m = max(1.0, 0.18 / (a + s2 + dk))
        want = int((a * m) ** 2 * 100000.0 + (s2 * m) ** 2 * 100000.0 + (dk * m) ** 2 * 100000.0 + 10)
        got, got48 = len(native(None, **p)), len(sound(None, **p))
        assert got == want and got48 == math.ceil(want * 160 / 147), (got, want, got48)
        print(f"   attack {a} sustain {s} decay {dk}: {want} samples = {want / NATIVE_SR:.4f} s; rendered {got} at 44100 and {got48} at 48000"
              f" ({got48 / SR:.4f} s){'   (stretched: under 0.18 in total)' if m > 1 else ''}")
    env = _render(None, dict(wave="square", frequency=0.3, attack=0.2, sustain=0.2, decay=0.3, punch=0.5, compression=0.0, volume=1.0))
    lv = [float(np.max(np.abs(env[k - 70:k + 70]))) for k in (2000, 4075, 6000, 12507)]
    print(f"   envelope levels (attack 0.2, sustain 0.2, punch 0.5, decay 0.3; a square is +-0.5): half-way up the attack {lv[0]:.3f}, "
          f"sustain start {lv[1]:.3f} (punch: 0.5 x 2), sustain half-way {lv[2]:.3f}, decay half-way {lv[3]:.3f}")

    print("4. the same seed and parameters give the same samples")
    for name in ("explosion", "hit", "laser"):
        p = PRESETS[name](np.random.default_rng(11))
        h = [digest(sound(np.random.default_rng(3), **p)) for _ in range(2)]
        other = digest(sound(np.random.default_rng(4), **p))
        assert h[0] == h[1]
        print(f"   {name:<9} wave {p['wave']:<8} sha256 {h[0]} twice; with another noise seed {other}"
              f"{'' if p['wave'] in ('white', 'pink', 'holo') else ' (no random noise in this wave, so the same)'}")
    a, b = PRESETS["pickup"](np.random.default_rng(1)), PRESETS["pickup"](np.random.default_rng(1))
    assert a == b and a != PRESETS["pickup"](np.random.default_rng(2))
    print("   the buttons too: a generator seed gives the same parameters every time")

    print("5. Bfxr's text formats")
    rng = np.random.default_rng(99)
    n = 0
    for engine, book in (("bfxr", PRESETS), ("bfxr2", PRESETS_BFXR2)):
        for _ in range(300):
            for make in list(book.values()) + [lambda g, e=engine: randomize(g, engine=e)]:
                p = make(rng)
                p = mutate(p, rng) if rng.random() < 0.3 else p
                if p["wave"] not in WAVE_IDS[engine]:
                    continue
                q = quantize(p)
                t = to_bfxr(q)
                assert from_bfxr(t) == q and to_bfxr(from_bfxr(t)) == t, (p, q)
                if engine == "bfxr2":
                    assert q == p                              # JSON keeps every digit
                else:
                    assert all(k == "wave" or abs(q[k] - p[k]) < 1e-4 for k in NAMES)
                n += 1
    print(f"   {n} sounds: from_bfxr(to_bfxr(p)) == p for every p already in Bfxr's precision; Bfxr2 JSON is exact for any p")
    sample = "0,0.5,,0.0559,0.4421,0.3176,0.3,0.6524,,,,,,,,,0.4285,0.6165,,,,,,,,1,,,,,,,masterVolume"
    p, locked = from_bfxr(sample, with_locked=True)
    assert to_bfxr(p, locked) == sample and locked == ("volume",)
    print(f"   a hand-written Bfxr string reads and writes back unchanged: {sample}")
    link = "Bfxr~x~" + "~".join(json.dumps(v) for _, v in sorted((_NEW_NAME[k], 0 if k == "wave" else spec(k, "bfxr2")[0]) for k in NAMES))
    assert from_bfxr(link) == defaults("bfxr2")
    print("   a Bfxr2 link string of the defaults reads back as the Bfxr2 defaults")
    for bad in ("3,,0.3,,0.4", "hello", '{"synth_type": "Footsteppr", "params": {}}'):
        try:
            from_bfxr(bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    try:
        sound(None, pitch=1)
        raise AssertionError
    except TypeError:
        pass
    print("   malformed text and unknown parameter names are errors")
    one = PRESETS["jump"](np.random.default_rng(3))
    text = "-1>0.5>" + ">".join(f"{i}|{to_bfxr(one) if i < 2 else ''}|{0.5 * i}|{1 - 0.5 * i}|false" for i in range(5))
    tracks, vol = from_bfxr_mix(text)
    solo, both = native(None, **quantize(one)), mix_native(None, tracks, vol)
    want = np.zeros(11025 + len(solo))
    want[:len(solo)] += 0.5 * solo
    want[11025:] += 0.5 * 0.5 * solo
    assert len(tracks) == 2 and vol == 0.5 and np.allclose(both, want, atol=1e-12)
    print("   a mixer string with two filled slots: the mix equals the first sound plus the second, 11025 samples later "
          "(onset 0.5 = 0.25 s) at half its level, sample for sample")

    print("6. the buttons stay inside Bfxr's ranges and take every branch")
    rng = np.random.default_rng(5)
    for engine, book in (("bfxr", PRESETS), ("bfxr2", PRESETS_BFXR2)):
        for name, make in book.items():
            waves, silent = {}, 0
            for _ in range(400):
                p = make(rng)
                for k in NAMES:
                    if k != "wave":
                        _, lo, hi = spec(k, engine)
                        assert lo <= p[k] <= hi, (name, k, p[k])
                waves[p["wave"]] = waves.get(p["wave"], 0) + 1
                pl = _Plan(_full(p))
                silent += pl.period0 > pl.maxp0 and pl.minf > 0
            print(f"   {engine:<5} {name:<9} waves {dict(sorted(waves.items()))}"
                  + (f"   {silent} of 400 start below their own frequency cutoff and are silent, as in Bfxr" if silent else ""))

    print("7. time to make a sound (one core)")
    rng = np.random.default_rng(8)
    for label, p in (("pickup", PRESETS["pickup"](rng)), ("explosion", PRESETS["explosion"](rng)),
                     ("laser with swept filters", {**PRESETS["laser"](rng), "lowpass": 0.6, "lowpass_sweep": 0.3}),
                     ("longest Bfxr sound, 10 harmonics", dict(wave="saw", attack=1, sustain=1, decay=1, harmonics=1, harmonics_falloff=0.3)),
                     ("longest Bfxr sound, swept filters", dict(wave="white", attack=1, sustain=1, decay=1, lowpass=0.5, lowpass_sweep=0.2))):
        t0 = time.perf_counter()
        x = sound(np.random.default_rng(1), **p)
        print(f"   {label:<34} {len(x) / SR:6.3f} s of sound in {time.perf_counter() - t0:6.3f} s")
    print("all checks passed")


if __name__ == "__main__":
    _selftest()
