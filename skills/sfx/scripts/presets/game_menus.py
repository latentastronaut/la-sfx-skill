"""Game menus and results: level-up and game-over jingles, cursor moves, confirm and cancel pairs, the correct bell and
the wrong buzzer, each in several worlds.

Every jingle is an original note pattern, not a transcription. The Game Boy menu press and refusal sounds are
reproductions, not originals: `menu_move_8bit_gb_cursor`, `wrong_buzzer_8bit_denied` and `confirm_cancel_gb_pair` play
the button press and the 'denied' sound of the Game Boy Pokemon games from published register values [S].

In the notes on how each is made, [S] marks a value a published source states (or arithmetic on a sourced formula), [M]
one measured from a reference recording (used as a reference only, no samples taken), [K] something remembered and not
checked, and [I] a guess.

The worlds come from their toolkits, so the takes of one world sound like one machine: every 8-bit take is
`sfx_chip.mix`, every SNES take goes through `sfx_snes.mix`, every Mega Drive take ends in `sfx_megadrive.dac`.
"""
import numpy as np

import sfx_chip as chip
import sfx_dsp as d
import sfx_megadrive as md
import sfx_snes as snes
from sfx_bars import BAR, bar, strike
from sfx_dsp import SR, secs
from sfx_notes import hz, play
from sfx_presets import preset, sound

sound("level_up", "Level up")
sound("game_over", "Game over")
sound("menu_move", "Menu move")
sound("confirm_cancel", "Confirm and cancel")
sound("success_ding", "Correct")
sound("wrong_buzzer", "Wrong")


# ================================================================ level_up
@preset("level_up", "8-bit fanfare, plain", "8-bit", "jingle", level=-20.0, heard="kept", use="Level up, 8-bit; one second, no drums")
def level_up_8bit_fanfare_plain(rng):
    """NES voices: pulse 50% melody C5 G4 C5 G4, then Bb4 Bb4 B4 rising a semitone into a held C5 with 6 Hz vibrato; the
    second pulse a major third above; triangle bass. The shape of the Game Boy Pokemon level-up [S] (short notes,
    chromatic neighbours, a final note four times longer) with new notes."""
    lead = [("C5", 4, {"dec": 1}), ("G4", 2), ("C5", 2), ("G4", 2), ("Bb4", 3, {"dec": 1}), ("Bb4", 3, {"dec": 1}),
            ("B4", 3, {"dec": 1}), ("C5", 50, {"dec": 4, "vib": (25, 6.0, 9)})]
    harm = [("E5", 4, {"dec": 1}), ("E5", 2), ("E5", 2), ("E5", 2), ("D5", 3, {"dec": 1}), ("D5", 3, {"dec": 1}),
            ("D#5", 3, {"dec": 1}), ("E5", 50, {"dec": 4, "vib": (25, 6.0, 9)})]
    bass = [("C3", 10, {"gate": 8}), ("G2", 9, {"gate": 8}), ("C3", 50, {"gate": 40})]
    return d.finish(chip.mix([("p50", lead, {"vol": 11}), ("p50", harm, {"vol": 8}), ("tri", bass)]))


@preset("level_up", "8-bit fanfare with crash", "8-bit", "jingle", level=-20.0, heard="kept",
        use="Level up, 8-bit; one second, with drums and a crash")
def level_up_8bit_fanfare_crash(rng):
    """A tune in G: pulse 25% runs D5 G5 B5 up to a held D6, steps down to C6 over an F chord (the bVII lift of the NES
    victory fanfares [S]) and back to D6 with vibrato. The second pulse plays the chords as one-note-per-frame
    arpeggios; triangle bass, noise ticks and one crash."""
    lead = [("D5", 3), ("G5", 3), ("B5", 3), ("D6", 9, {"dec": 3}), ("C6", 6, {"dec": 3}), ("C6", 3),
            ("D6", 45, {"dec": 4, "vib": (20, 6.5, 10)})]
    chords = [("G4", 18, {"arp": (0, 4, 7), "dec": 6}), ("F4", 9, {"arp": (0, 4, 7), "dec": 4}),
              ("G4", 45, {"arp": (0, 4, 7, 12), "dec": 5})]
    bass = [("G2", 9, {"gate": 7}), ("G2", 9, {"gate": 7}), ("F2", 9, {"gate": 7}), ("G2", 45, {"gate": 36})]
    tick = (1, 1, {"vol": 6})
    noise = [tick, (None, 2)] * 9 + [(5, 30, {"vol": 12, "dec": 2})]
    return d.finish(chip.mix([("p25", lead, {"vol": 12}), ("p50", chords, {"vol": 8}), ("tri", bass), ("noise", noise)]))


@preset("level_up", "8-bit fanfare, long", "8-bit", "jingle", level=-20.0, heard="kept",
        use="Victory or stage clear, 8-bit; long, about four seconds")
def level_up_8bit_fanfare_long(rng):
    """Four bars at 7 frames per step in G over the I - bVI - bVII - I climb of the NES-era victory fanfares [S for the
    chords]. A new melody: a dotted 'daa da-da' figure on each chord (heroic dotted rhythm on triad notes [S]), ending
    on a held G6 with vibrato. Pulse 50% lead, pulse 25% chord arpeggios, triangle bass, noise hat and snare, a snare
    run into the last bar and a crash."""
    u = 7

    def n(note, units, **o):
        return (note, units * u, {"dec": max(2, units * u // 6), **o})
    lead = [n("G4", 2), n("B4", 1), n("D5", 1), n("G5", 4),
            n("Eb5", 2), n("Bb4", 1), n("Eb5", 1), n("G5", 2), n("Bb5", 2),
            n("A5", 2), n("F5", 1), n("A5", 1), n("C6", 2), n("A5", 1), n("C6", 1),
            n("D6", 2), n("B5", 1), n("D6", 1), ("G6", 10 * u, {"dec": 6, "vib": (22, 6.0, 12)})]
    chords = []
    for root, third in (("G4", 4), ("Eb4", 4), ("F4", 4)):
        chords += [(root, 2 * u, {"arp": (0, third, 7), "dec": 3})] * 4
    chords += [("G4", 2 * u, {"arp": (0, 4, 7), "dec": 3})] * 2 + [("G4", 10 * u, {"arp": (0, 4, 7, 12), "dec": 7})]
    bass = []
    for root, fifth in (("G2", "D3"), ("Eb3", "Bb2"), ("F3", "C3")):
        bass += [(root, 3 * u, {"gate": 3 * u - 3}), (root, u, {"gate": u - 2}), (fifth, 2 * u, {"gate": 2 * u - 3}), (root, 2 * u, {"gate": 2 * u - 3})]
    bass += [("G2", 2 * u, {"gate": 2 * u - 3}), ("D3", 2 * u, {"gate": 2 * u - 3}), ("G2", 10 * u, {"gate": 8 * u})]
    hat, snare = (1, 1, {"vol": 5}), (7, 5, {"vol": 10, "dec": 1})
    step_h, step_s = [hat, (None, u - 1)], [snare, (None, u - 5)]
    noise = (step_h * 2 + step_s + step_h * 3 + step_s + step_h) * 3 + step_s * 4 + [(6, 10 * u, {"vol": 12, "dec": 3})]
    return d.finish(chip.mix([("p50", lead, {"vol": 12}), ("p25", chords, {"vol": 7}), ("tri", bass), ("noise", noise)]))


@preset("level_up", "SNES brass fanfare", "16-bit", "jingle", level=-20.0, heard="kept",
        use="Level up, SNES-style brass and strings; 2.5 seconds")
def level_up_16bit_brass_strings(rng):
    """Sample-like brass plays two pickups on G4, then C5, E5 and a held G5 (the major-triad fanfare shape [S]); a string
    pad holds C major, a slap bass marks the roots and four soft bells climb C6 E6 G6 C7 on the last note. All through
    the 32 kHz stage and a 144 ms echo [S for the rate and the 16 ms echo steps]."""
    brass = play(snes.brass, [("G4", 1), ("G4", 1), ("C5", 3), ("E5", 1), (("G5", "E5", "C5"), 10)], 0.1)
    strings = play(snes.strings, [(None, 2), (("C4", "E4", "G4"), 4), (("C4", "E4", "G4", "C5"), 10)], 0.1)
    bass = play(snes.slap, [(None, 2), ("C2", 3), ("G2", 1), ("C2", 5)], 0.1)
    parts = [(d.pan(brass, -0.15), 0, 0), (d.pan(strings, 0.2), 0, -9), (bass, 0, -5)]
    for i, nn in enumerate(("C6", "E6", "G6", "C7")):
        parts.append((d.pan(snes.bell(hz(nn)), 0.4 - 0.25 * i), 0.6 + 0.07 * i, -11))
    return d.finish(snes.mix(parts, steps=9, feedback=0.4, mix=0.3), fade_out=0.05)


@preset("level_up", "SNES bell jingle", "16-bit", "jingle", level=-20.0, heard="kept", use="Item found or level up, SNES-style bells; gentle")
def level_up_16bit_bells(rng):
    """Soft bell samples only, over a slap bass: E6 and G6, then F6 with Bb5 (a flat-seven chord), then C7 G6 E6 struck
    30 ms apart as the arrival, with a quiet string pad under it. A 192 ms echo with 0.5 feedback does the work of a room
    [S: the console has no reverb, only this echo]."""
    parts = [(d.pan(snes.bell(hz("E6"), bright=1.3), -0.3), 0.0, -3), (d.pan(snes.bell(hz("G6"), bright=1.3), 0.3), 0.08, -3),
             (d.pan(snes.bell(hz("F6"), bright=1.3), -0.2), 0.24, -3), (d.pan(snes.bell(hz("Bb5"), bright=1.3), 0.2), 0.24, -5),
             (d.pan(snes.bell(hz("C7"), bright=1.3), 0.0), 0.48, 0), (d.pan(snes.bell(hz("G6"), bright=1.3), 0.35), 0.51, -2),
             (d.pan(snes.bell(hz("E6"), bright=1.3), -0.35), 0.54, -2),
             (play(snes.slap, [("C3", 2.4), ("Bb2", 2.4), ("C3", 5)], 0.1), 0, -6),
             (play(snes.strings, [(None, 4.8), (("C4", "G4", "E5"), 7)], 0.1), 0, -12)]
    return d.finish(snes.mix(parts, steps=12, feedback=0.5, mix=0.32), fade_out=0.05)


@preset("level_up", "Mega Drive FM brass", "16-bit", "jingle", level=-20.0, heard="kept", use="Level up, Mega Drive-style; gritty FM brass")
def level_up_md_fm_brass(rng):
    """4-operator FM brass playing whole triads that move together: C, C, Bb, Bb in a dotted rhythm, then a higher C chord
    held. FM bass under it, a PSG square arpeggio on the arrival, all out through the 9-bit converter."""
    u = 0.09
    brass = play(md.brass, [(("E4", "G4", "C5"), 3), (("E4", "G4", "C5"), 1), (("F4", "Bb4", "D5"), 3), (("F4", "Bb4", "D5"), 1),
                            (("G4", "C5", "E5", "G5"), 12)], u)
    bass = play(md.bass, [("C2", 3), ("C2", 1), ("Bb1", 3), ("Bb1", 1), ("C2", 8)], u)
    parts = [(brass, 0, 0), (bass, 0, -3)]
    for i, nn in enumerate(("C6", "E6", "G6", "C7", "G6", "C7")):
        parts.append((md.psg(hz(nn), 0.12), 8 * u + 0.06 * i, -20))
    return d.finish(md.dac(d.mono(d.layer(parts))))


@preset("level_up", "SNES fanfare, long", "16-bit", "jingle", level=-20.0, heard="kept",
        use="Victory or results screen, SNES-style brass; long, 4.5 seconds")
def level_up_16bit_fanfare_long(rng):
    """Three two-beat bars and a held chord at 150 BPM. A new brass melody, C5 C5 G5 | A5 G5 F5 A5 | Bb5 A5 Bb5 D6 | C6
    held, each bar starting on a dotted note [S: dotted rhythms, triad notes]. String pad on C, F, Bb, C; slap bass; a
    low drum on the last chord; bells climbing twice on the hold; the longest echo the console allows, 240 ms [S]."""
    u = 0.1
    brass = play(snes.brass, [("C5", 3), ("C5", 1), ("G5", 4), ("A5", 3), ("G5", 1), ("F5", 2), ("A5", 2),
                              ("Bb5", 3), ("A5", 1), ("Bb5", 2), ("D6", 2), (("C6", "G5", "E5"), 11)], u)
    strings = play(snes.strings, [(("C4", "E4", "G4"), 8), (("C4", "F4", "A4"), 8), (("D4", "F4", "Bb4"), 8), (("C4", "G4", "C5", "E5"), 12)], u)
    bass = play(snes.slap, [("C2", 3), ("C2", 1), ("G2", 2), ("C2", 2), ("F2", 3), ("F2", 1), ("C3", 2), ("F2", 2),
                            ("Bb1", 3), ("Bb1", 1), ("F2", 2), ("Bb1", 2), ("C2", 5)], u)
    k = secs(0.6)
    tt = np.arange(k) / SR
    drum = d.sine(65.0 * (1.0 + 0.8 * np.exp(-tt / 0.02))) * np.exp(-tt / 0.16)
    parts = [(d.pan(brass, -0.15), 0, 0), (d.pan(strings, 0.2), 0, -9), (bass, 0, -5), (drum, 2.4, -4)]
    for i, nn in enumerate(("C6", "E6", "G6", "C7", "E6", "G6", "C7", "E7")):
        parts.append((d.pan(snes.bell(hz(nn)), 0.5 - 0.14 * i), 2.5 + 0.1 * i, -12))
    return d.finish(snes.mix(parts, steps=15, feedback=0.35, mix=0.28), fade_out=0.08, tail_db=-45.0)


@preset("level_up", "Arcade chord stab", "arcade", "jingle", level=-19.0, heard="kept", use="Level up or power-up in a modern game; punchy")
def level_up_arcade_stab(rng):
    """A short noise riser and three saw plucks (G4 C5 E5, 60 ms apart) lead into a detuned-saw C major stab whose filter
    snaps shut, with a pitched sub thump under it and a scatter of tiny high bar pings after it; widened, a short room.
    The stab is the sync point, 0.18 s in."""
    hit = 0.18
    parts = []
    for i, nn in enumerate(("G4", "C5", "E5")):
        n = secs(0.12)
        f = hz(nn)
        parts.append((d.lp(d.saw(f, n) + 0.4 * d.square(2 * f, n), 4000.0) * d.perc(n, 0.001, 0.12), i * 0.06, -4))
    n = secs(hit)
    parts.append((d.sweep(d.noise(n, rng), "bp", d.glide(n, 1200.0, 9000.0), q=2.0) * d.line(n, 0.0, 1.0, 2.0), 0, -16))
    n = secs(1.0)
    tt = np.arange(n) / SR
    chord = sum(d.saw(hz(nn) * det, n, phase=rng.uniform()) for nn in ("C4", "G4", "C5", "E5", "G5", "C6") for det in (0.996, 1.004))
    chord = d.sweep(chord / 6.0, "lp", 900.0 + 7000.0 * np.exp(-tt / 0.22), q=1.1) * d.perc(n, 0.002, 0.9)
    parts.append((d.widen(d.saturate(chord, 1.5), rng, 0.5), hit, 0))
    k = secs(0.4)
    tk = np.arange(k) / SR
    parts.append((d.sine(65.4 * (1.0 + np.exp(-tk / 0.02))) * np.exp(-tk / 0.12), hit, -10))
    for _ in range(9):
        f = hz("C7") * 2.0 ** (rng.choice([0, 2, 4, 7, 9, 12]) / 12.0)
        parts.append((d.pan(bar(f, (1.0, 2.756), (1.0, 0.3), (0.06, 0.03), secs(0.25)), rng.uniform(-0.8, 0.8)),
                      hit + rng.uniform(0.03, 0.55), -20))
    return d.finish(d.reverb(d.layer(parts), t60=0.7, mix=0.12, bright=0.7, seed=int(rng.integers(1 << 30))), fade_out=0.08), {"hit": hit}


@preset("level_up", "Soft rising bells", "ui", "jingle", level=-22.0, heard="kept", use="Achievement or goal reached in an app; soft")
def level_up_ui_bells(rng):
    """For an app, not a game: a quiet sine glides up a fifth (C5 to G5) and hands over to two soft bar notes, C6 then G6,
    110 ms apart, the second a little louder. Soft mallet, small room. Unlike the `chime` recipe (a struck major
    arpeggio), the rise here is a glide and the notes are an open fifth."""
    n = secs(0.2)
    swell = d.sine(d.glide(n, hz("C5"), hz("G5"))) * d.bell_curve(n, 0.75, 0.22)
    parts = [(swell, 0, -12)]
    for i, (nn, g) in enumerate((("C6", -2), ("G6", 0))):
        parts.append((d.modal([hz(nn), hz(nn) * 2.0, hz(nn) * 4.0], [0.9, 0.4, 0.2], [1.0, 0.15, 0.05], secs(0.9), hardness=0.25), 0.17 + 0.11 * i, g))
    return d.finish(d.reverb(d.layer(parts), t60=0.4, mix=0.1, bright=0.6, seed=int(rng.integers(1 << 30))), fade_out=0.1, tail_db=-50.0)


# ================================================================ game_over
@preset("game_over", "8-bit slowing fall", "8-bit", "jingle", level=-20.0, heard="kept", use="Game over or lost a life, 8-bit; two seconds, slowing")
def game_over_8bit_slowing_fall(rng):
    """One thin 25% pulse falls G4 E4 C4, each note longer than the last (the slowing and the missing drums of the
    best-known game-over theme [S]), then Ab3 over an F minor bass falls a semitone to G3 over C (the minor plagal
    cadence [S]). The last chord is a bare fifth, because a major third there reads as a win. Volume steps down to
    nothing."""
    lead = [("G4", 12, {"dec": 2}), ("E4", 14, {"dec": 2}), ("C4", 18, {"dec": 3}), ("Ab3", 22, {"dec": 4}), ("G3", 54, {"dec": 4})]
    low = [(None, 44), ("C4", 22, {"dec": 4}), ("C3", 54, {"dec": 5})]
    bass = [(None, 44), ("F2", 22, {"gate": 20}), ("C2", 54, {"gate": 44})]
    return d.finish(chip.mix([("p25", lead, {"vol": 12}), ("p50", low, {"vol": 7}), ("tri", bass)]))


@preset("game_over", "8-bit lament, sliding end", "8-bit", "jingle", level=-20.0, heard="kept", use="Game over, 8-bit; sad tune, last note slides down")
def game_over_8bit_lament(rng):
    """A 12.5% pulse steps down E5 D5 C5 B4 to A4, each note longer, with a second pulse a third below (through G#, the
    dominant) and a triangle bass A - F - E - A. The final A4 and E4 hold, then both slide down a quarter-tone per frame
    while fading: the chip 'falling off the screen' gesture [K]."""
    lead = [("E5", 10, {"dec": 2}), ("D5", 11, {"dec": 2}), ("C5", 13, {"dec": 3}), ("B4", 15, {"dec": 3}),
            ("A4", 20), ("A4", 30, {"dec": 3, "slide": -0.5})]
    low = [("C5", 10, {"dec": 2}), ("B4", 11, {"dec": 2}), ("A4", 13, {"dec": 3}), ("G#4", 15, {"dec": 3}),
           ("E4", 20), ("E4", 30, {"dec": 4, "slide": -0.5})]
    bass = [("A2", 21, {"gate": 19}), ("F2", 13, {"gate": 11}), ("E2", 15, {"gate": 13}), ("A2", 26)]
    return d.finish(chip.mix([("p12", lead, {"vol": 13}), ("p25", low, {"vol": 8}), ("tri", bass)]))


@preset("game_over", "8-bit game over, long", "8-bit", "jingle", level=-20.0, heard="kept", use="Game over screen, 8-bit; long, about four seconds")
def game_over_8bit_long(rng):
    """Built on what makes the famous one work [S]: it starts like cheerful in-game music (three short staccato notes,
    F5 C5 A4), then every phrase is slower (D5 C5 Bb4 over the IV chord, Db5 C5 Ab4 over the minor iv), no noise channel
    at all, and a long last note, F4 over a bare fifth, fading in steps. New notes in F; the cadence is minor plagal."""
    lead = [("F5", 8, {"gate": 5}), ("C5", 8, {"gate": 5}), ("A4", 14, {"dec": 3}),
            ("D5", 16, {"dec": 3}), ("C5", 16, {"dec": 3}), ("Bb4", 20, {"dec": 4}),
            ("Db5", 20, {"dec": 4}), ("C5", 22, {"dec": 4}), ("Ab4", 28, {"dec": 5}), ("F4", 90, {"dec": 7})]
    low = [("A4", 8, {"gate": 5}), ("A4", 8, {"gate": 5}), ("F4", 14, {"dec": 3}),
           ("F4", 16, {"dec": 3}), ("F4", 16, {"dec": 3}), ("D4", 20, {"dec": 4}),
           ("F4", 20, {"dec": 4}), ("F4", 22, {"dec": 4}), ("Db4", 28, {"dec": 5}), ("C4", 90, {"dec": 10})]
    bass = [("F3", 8, {"gate": 5}), ("F3", 8, {"gate": 5}), ("F3", 14, {"gate": 10}),
            ("Bb2", 16, {"gate": 13}), ("Bb2", 16, {"gate": 13}), ("Bb2", 20, {"gate": 16}),
            ("Bb2", 20, {"gate": 16}), ("Bb2", 22, {"gate": 18}), ("Bb2", 28, {"gate": 22}), ("F2", 90, {"gate": 70})]
    return d.finish(chip.mix([("p50", lead, {"vol": 12}), ("p25", low, {"vol": 7}), ("tri", bass)]))


@preset("game_over", "SNES brass lament", "16-bit", "jingle", level=-20.0, heard="kept",
        use="Game over, SNES-style brass and strings; mournful, three seconds")
def game_over_16bit_strings(rng):
    """Sample-like brass falls A4 F4 D4 with growing gaps, then Bb3 sinks a semitone to a long A3 while the string pad
    moves G minor to an open D chord (minor plagal cadence, slowing, no drums [S]). One soft bell on the last chord,
    slap bass on the roots, a 192 ms echo."""
    brass = play(snes.brass, [("A4", 0.22), ("F4", 0.27), ("D4", 0.34), ("Bb3", 0.56), ("A3", 0.85)])
    strings = play(snes.strings, [(("D3", "A3", "D4", "F4"), 0.83), (("G3", "Bb3", "D4"), 0.56), (("D3", "A3", "D4"), 0.85)])
    bass = play(snes.slap, [("D2", 0.83), ("G2", 0.56), ("D2", 0.5)])
    parts = [(d.pan(brass, -0.15), 0, 0), (d.pan(strings, 0.2), 0, -7), (bass, 0, -6), (d.pan(snes.bell(hz("D5"), bright=0.6), 0.3), 1.39, -12)]
    return d.finish(snes.mix(parts, steps=12, feedback=0.4, mix=0.3), fade_out=0.08, tail_db=-45.0)


@preset("game_over", "Mega Drive FM wilt", "16-bit", "jingle", level=-20.0, heard="kept", use="Game over, Mega Drive-style; sour notes that droop")
def game_over_md_fm(rng):
    """4-operator FM brass in parallel minor thirds falls by semitones (E4+G4, Eb4+Gb4, D4+F4), each longer; then the last
    pair, Db4+E4, is held and bent down a fourth over a second on an exponential curve (a straight slide sounds like a
    dive-bomb) with a slow tremolo. FM bass on the first and last notes; the converter's step grows audible in the
    fade [S]."""
    parts, t = [], 0.0
    for a, b, dur in (("E4", "G4", 0.2), ("Eb4", "Gb4", 0.24), ("D4", "F4", 0.29)):
        parts += [(md.brass(hz(a), dur), t, 0), (md.brass(hz(b), dur), t, 0)]
        t += dur
    n = secs(1.05)
    tt = np.arange(n) / SR
    bend = 2.0 ** (-5.0 / 12.0 * (tt / 1.05) ** 1.5)
    trem = (1.0 - 0.25 * (0.5 - 0.5 * np.cos(2 * np.pi * 5.0 * tt)) * np.clip(tt / 0.4, 0, 1)) * np.exp(-tt / 0.6)
    for nn in ("Db4", "E4"):
        parts.append((d.fade(md.fm4(hz(nn) * bend, n, md.BRASS_OPS, fb=0.6) * trem, 0.004, 0.08), t, 0))
    parts += [(md.bass(hz("E2"), 0.4), 0, -3), (md.bass(hz("A1"), 0.6), t, -3)]
    return d.finish(md.dac(d.mono(d.layer(parts))))


@preset("game_over", "SNES lament, long", "16-bit", "jingle", level=-20.0, heard="kept",
        use="Game over or defeat screen, SNES-style; long, nearly five seconds")
def game_over_16bit_long(rng):
    """A new brass melody over a string pad, E5 D5 C5 | C5 A4 | A4 F4 | E4 held, each bar longer than the last (a
    ritardando [S]); chords A minor, F, D minor, A minor (iv to i, the minor plagal cadence [S]). Slap bass on the
    changes, one low drum and one soft bell on the final chord, the 240 ms echo."""
    brass = play(snes.brass, [("E5", 0.42), ("D5", 0.21), ("C5", 0.21), ("C5", 0.47), ("A4", 0.47), ("A4", 0.5), ("F4", 0.5), ("E4", 1.0)])
    strings = play(snes.strings, [(("A3", "C4", "E4"), 0.84), (("F3", "A3", "C4"), 0.94), (("D3", "F3", "A3"), 1.0), (("A2", "E3", "A3", "C4"), 1.0)])
    bass = play(snes.slap, [("A2", 0.84), ("F2", 0.94), ("D2", 1.0), ("A1", 0.5)])
    k = secs(0.8)
    tt = np.arange(k) / SR
    drum = d.sine(55.0 * (1.0 + 0.8 * np.exp(-tt / 0.02))) * np.exp(-tt / 0.2)
    parts = [(d.pan(brass, -0.15), 0, 0), (d.pan(strings, 0.2), 0, -7), (bass, 0, -6), (drum, 2.78, -5),
             (d.pan(snes.bell(hz("A5"), bright=0.6), 0.3), 2.78, -13)]
    return d.finish(snes.mix(parts, steps=15, feedback=0.35, mix=0.3), fade_out=0.1, tail_db=-45.0)


@preset("game_over", "Arcade power-down", "arcade", "jingle", level=-19.0, heard="kept", use="Player dies in a modern game; power-down, then thump")
def game_over_arcade_drop(rng):
    """The modern 'you died' sting, not a tune: a saw and a square fall from 440 to 55 Hz on an exponential curve in
    0.9 s while a resonant low-pass closes from 4 kHz to 200 Hz, ending in a pitched sub thump with a little noise. The
    thump is a second mark."""
    n = secs(0.9)
    f = d.glide(n, 440.0, 55.0)
    y = d.sweep(d.saw(f) + 0.7 * d.square(f), "lp", d.glide(n, 4000.0, 200.0), q=1.3) * d.line(n, 1.0, 0.7)
    k = secs(0.7)
    tk = np.arange(k) / SR
    thump = d.sine(45.0 * (1.0 + 1.5 * np.exp(-tk / 0.015))) * np.exp(-tk / 0.09) + d.lp(d.noise(k, rng), 400.0) * np.exp(-tk / 0.03)
    x = d.saturate(d.layer([(d.fade(y, 0.003, 0.02), 0, -4), (thump, 0.9, 0)]), 1.6)
    return d.finish(x), {"start": 0.0, "thump": 0.9}


@preset("game_over", "Sad trombone with vibrato", "cartoon", "jingle", level=-20.0, heard="kept", use="A comic fail or letdown; sad 'wah wah wah'")
def game_over_cartoon_sad_horn(rng):
    """The 'sad trombone' gag editors use for any fail, in the style of the stock 'wah wah wah waaah': a saw through a
    low-pass that swells open on each note (600 to 1800 Hz in 80 ms), Bb3 A3 Ab3 for 0.4 s each, then G3 held 1.2 s with
    a 6 Hz vibrato that deepens to 40 cents and a last slide down a semitone. A small room."""
    parts, t = [], 0.0
    for nn, dur in (("Bb3", 0.4), ("A3", 0.4), ("Ab3", 0.4), ("G3", 1.2)):
        n = secs(dur)
        tt = np.arange(n) / SR
        f = np.full(n, hz(nn))
        if dur > 1.0:
            f = f * 2.0 ** ((40.0 * (tt / dur) * np.sin(2 * np.pi * 6.0 * tt) - 100.0 * np.clip((tt - dur + 0.3) / 0.3, 0, 1)) / 1200.0)
        y = d.sweep(d.saw(f), "lp", 600.0 + 1200.0 * (1.0 - np.exp(-tt / 0.03)), q=1.6)
        parts.append((d.fade(y * (1.0 - 0.3 * tt / dur), 0.02, 0.07), t, 0))
        t += dur
    return d.finish(d.reverb(d.layer(parts), t60=0.5, mix=0.1, bright=0.4, seed=int(rng.integers(1 << 30))), fade_out=0.05)


@preset("game_over", "Soft falling notes", "ui", "jingle", level=-22.0, heard="kept", use="Out of tries in a quiz or puzzle app; gentle")
def game_over_ui_soft(rng):
    """The polite version: soft bar notes G5, Eb5, C5 (a C minor chord downwards), the gaps growing from 160 to 210 ms,
    each note a little quieter and the last one ringing longest. Soft mallet, small room."""
    parts = []
    for nn, at, g, ring in (("G5", 0.0, 0, 0.7), ("Eb5", 0.16, -2, 0.8), ("C5", 0.37, -3, 1.3)):
        f = hz(nn)
        parts.append((d.modal([f, f * 2.0, f * 3.0], [ring, ring * 0.4, ring * 0.2], [1.0, 0.12, 0.04], secs(ring), hardness=0.2), at, g))
    return d.finish(d.reverb(d.layer(parts), t60=0.5, mix=0.1, bright=0.5, seed=int(rng.integers(1 << 30))), fade_out=0.1, tail_db=-50.0)


# ================================================================ menu_move
@preset("menu_move", "Game Boy cursor flutter", "8-bit", "feedback", level=-25.0, heard="kept",
        use="Menu cursor or button press, Game Boy-style; high flutter")
def menu_move_8bit_gb_cursor(rng):
    """The Game Boy Pokemon button press [S]: one 50% pulse channel playing register values 1984, 2000, 1984, 2000, which
    the console's formula turns into 2048 and 2731 Hz (a fourth apart): three one-frame notes at volumes 9, 8, 9, then
    the upper note held 12 frames at volume 10, fading a step per frame. The frame lengths are a reading of the data's
    units [I]."""
    ev = [(2048.0, 1, {"vol": 9}), (2731.0, 1, {"vol": 8}), (2048.0, 1, {"vol": 9}), (2731.0, 12, {"vol": 10, "dec": 1})]
    return d.finish(chip.mix([("p50", ev)], machine="gb"))


@preset("menu_move", "NES cursor tick", "8-bit", "feedback", level=-25.0, heard="kept", use="Moving the cursor in an 8-bit menu; tiny bright tick")
def menu_move_8bit_tick(rng):
    """The NES pulse at 25% width, 1 to 3 frames per note [S for the range]: A6 for one frame as a grace note, then A5 for
    two frames, volume falling a step per frame. 50 ms."""
    return d.finish(chip.mix([("p25", [("A6", 1, {"vol": 10}), ("A5", 2, {"vol": 9, "dec": 1})])]))


@preset("menu_move", "NES soft tok", "8-bit", "feedback", level=-25.0, heard="kept", use="Moving the cursor in an 8-bit menu; rounder, softer tok")
def menu_move_8bit_tri_tok(rng):
    """The 4-bit staircase triangle, which has no volume control [S], stepping E6, B5, E5 in three frames, with a
    one-frame noise tick on the front. Softer than any pulse blip. 50 ms."""
    return d.finish(chip.mix([("tri", [("E6", 1), ("B5", 1), ("E5", 1)]), ("noise", [(2, 1, {"vol": 4}), (None, 2)])]))


@preset("menu_move", "Mega Drive FM blip", "16-bit", "feedback", level=-25.0, heard="kept",
        use="Moving the cursor in a Mega Drive-style menu; glassy blip")
def menu_move_md_fm_blip(rng):
    """An FM carrier at 1000 Hz with a modulator at 2000 Hz whose index falls from 2 to 0 in 25 ms, so it starts glassy
    and ends as a sine; 60 ms, through the 9-bit converter."""
    n = secs(0.06)
    y = md.fm4(1000.0, n, ((2.0, 2.0, 0.0005, 0.008, 0.0), (1.0, 1.0, 0.0005, 0.02, 0.0), (1.0, 0.0, 0.001, 0.01, 0.0), (1.0, 0.0, 0.001, 0.01, 0.0)))
    return d.finish(md.dac(y))


@preset("menu_move", "Soft sine tick", "ui", "feedback", level=-27.0, heard="kept", use="Hovering over buttons in an app; barely there")
def menu_move_ui_tick(rng):
    """A 1400 Hz sine with a 3 ms attack and a 12 ms decay constant, plus a 1 ms band of noise at 3 kHz, 10% as loud, as
    the 'touch'. About 60 ms, meant to be nearly unnoticed."""
    n = secs(0.08)
    tt = np.arange(n) / SR
    y = d.fade(d.sine(1400.0, n) * np.exp(-tt / 0.012), 0.003, 0.0) + strike(n, rng, 2500.0, 3600.0, 0.001, -20)
    return d.finish(y)


@preset("menu_move", "Arcade rising blip", "arcade", "feedback", level=-24.0, heard="kept", use="Moving the cursor in a modern game menu; round blip")
def menu_move_arcade_blip(rng):
    """A sine glides from 620 to 830 Hz in 45 ms (a small rise reads as 'forward'), with a little second harmonic, a
    1.5 ms click on the front and light saturation for body."""
    n = secs(0.07)
    f = d.glide(n, 620.0, 830.0, 0.7)
    y = (d.sine(f) + 0.2 * d.sine(2 * f)) * d.perc(n, 0.001, 0.09) + strike(n, rng, 2000.0, 7000.0, 0.0015, -16)
    return d.finish(d.saturate(y, 1.5))


# ================================================================ confirm_cancel: matched pairs
def _pair(tag, world, confirm, cancel, take, use, level=-22.0, gap=0.45, drop=2.0, singles=True):
    """Register a preset that plays both sounds of a pair, and (with singles) the confirm and the cancel on their own, all
    from the same two functions. In the pair the cancel is `drop` dB quieter, as menus keep it, and `gap` s after the
    confirm ends; the cancel on its own is saved `drop` dB lower too. use maps "pair", "confirm" and "cancel" to each
    preset's job."""
    def c(rng):
        return d.finish(confirm(rng))

    def x(rng):
        return d.finish(cancel(rng))

    def both(rng):
        a, b = d.finish(confirm(rng)), d.finish(cancel(rng))
        b = b * d.db(d.loudest(a) - drop - d.loudest(b))
        at = len(a) / SR + gap
        return d.finish(d.layer([(a, 0, 0), (b, at, 0)])), {"confirm": 0.0, "cancel": at}

    todo = [(both, "pair", f"{take} pair", level)]
    if singles:
        todo += [(c, "confirm", f"{take} confirm", level), (x, "cancel", f"{take} cancel", level - drop)]
    for fn, suffix, tk, lv in todo:
        fn.__name__ = fn.__qualname__ = f"confirm_cancel_{tag}_{suffix}"
        preset("confirm_cancel", tk, world, "feedback", use=use[suffix], level=lv, heard="kept")(fn)


# The NES 50% pulse: D5 for 3 frames then A5 (up a fifth) for 10, volume stepping down each frame; the cancel an octave
# lower going the other way, A4 for 3 frames then F4 (down a major third) for 6, sagging a fifth of a semitone per frame.
_pair("8bit", "8-bit",
      lambda rng: chip.mix([("p50", [("D5", 3, {"vol": 12, "dec": 2}), ("A5", 10, {"vol": 12, "dec": 1})])]),
      lambda rng: chip.mix([("p50", [("A4", 3, {"vol": 11, "dec": 2}), ("F4", 6, {"vol": 10, "dec": 1, "slide": -0.2})])]),
      "8-bit",
      {"pair": "Both in one file, 8-bit menu: confirm, then cancel",
       "confirm": "Confirm or select, 8-bit menu; rising, confirm only",
       "cancel": "Cancel or go back, 8-bit menu; falling, cancel only"})

# The Game Boy Pokemon button press [S] (the menu_move Game Boy preset), then the same game's 'denied' sound [S]: two
# 25%-sounding pulses a fourth apart at 171 and 128 Hz, full volume, 4 frames on (the upper one dropping to 120 Hz, one
# step of its pitch sweep), 4 off, 15 on (the wrong_buzzer Game Boy preset).
_pair("gb", "8-bit",
      lambda rng: chip.mix([("p50", [(2048.0, 1, {"vol": 9}), (2731.0, 1, {"vol": 8}), (2048.0, 1, {"vol": 9}), (2731.0, 12, {"vol": 10, "dec": 1})])], machine="gb"),
      lambda rng: chip.mix([("p25", [(170.7, 2), (120.5, 2), (None, 4), (170.7, 15), (None, 1)], {"vol": 15}),
                            ("p25", [(128.1, 4), (None, 4), (128.1, 15), (None, 1)], {"vol": 15})], machine="gb"),
      "Game Boy",
      {"pair": "Both in one file, Game Boy-style: confirm, then refused"},
      singles=False)


def _cc16(notes, bright, damp):
    return lambda rng: snes.mix([(snes.bell(hz(nn), bright=bright, damp=damp), at, g) for nn, at, g in notes], steps=5, feedback=0.3, mix=0.25)


# The soft bell played A5 then D6 (up a fourth) 55 ms apart, bright, ringing about 0.4 s, with a short 80 ms console
# echo; the cancel the same bell an octave lower and muted, D5 then B4 (down a minor third), damped to under half the length.
_pair("16bit", "16-bit", _cc16((("A5", 0.0, -2), ("D6", 0.055, 0)), 1.3, 0.5), _cc16((("D5", 0.0, 0), ("B4", 0.05, -1)), 0.25, 0.22),
      "SNES bell",
      {"pair": "Both in one file, SNES-style bells: confirm, then cancel",
       "confirm": "Confirm or select, SNES-style menu; bright bell, confirm only",
       "cancel": "Cancel or go back, SNES-style menu; muted bell, cancel only"})


def _cc_arcade(f0, f1, dur, cut, ping):
    def make(rng):
        n = secs(dur + (0.3 if ping else 0.12))
        f = np.concatenate([d.glide(secs(dur), f0, f1), np.full(n - secs(dur), f1)])
        y = d.lp(d.triangle(f) + 0.3 * d.square(2 * f), cut) * d.perc(n, 0.001, dur * 2.0) + strike(n, rng, 2000.0, 8000.0, 0.0015, -14)
        if ping:
            y = y + d.pad_to(np.concatenate([np.zeros(secs(dur * 0.8)), bar(f1 * 2.0, (1.0, 2.756), (1.0, 0.3), (0.035, 0.015), secs(0.28)) * 0.5]), n)[:n]
        return d.saturate(y, 1.5)
    return make


# A triangle with a little square on top glides up an octave, 600 to 1200 Hz in 100 ms, bright, with a small bar ping as
# it arrives; the cancel glides down an octave, 900 to 450 Hz in 90 ms, low-passed at 1.5 kHz, with no ping.
_pair("arcade", "arcade", _cc_arcade(600.0, 1200.0, 0.1, 9000.0, True), _cc_arcade(900.0, 450.0, 0.09, 1500.0, False),
      "Arcade",
      {"pair": "Both in one file, modern game menu: confirm, then cancel",
       "confirm": "Confirm or select, modern game; chirp up, confirm only",
       "cancel": "Cancel or go back, modern game; slide down, cancel only"})


def _cc_ui(notes, partials, tau, cut):
    def make(rng):
        parts = []
        for nn, at, t2 in notes:
            n = secs(t2 * 6.0)
            tt = np.arange(n) / SR
            y = sum(a * np.sin(2 * np.pi * hz(nn) * k * tt) for k, a in partials) * np.exp(-tt / t2)
            parts.append((d.fade(y, 0.003, 0.01), at, 0))
        return d.lp(d.mono(d.layer(parts)), cut)
    return make


# A soft tone with second and third partials (40% and 25%), A5 then E6 (up a fifth), the second ringing with a 120 ms
# time constant; the cancel the same tone with the partials removed and a 1.2 kHz low-pass, E5 then C5 (down a major
# third), about 60% of the length.
_pair("ui", "ui", _cc_ui((("A5", 0.0, 0.03), ("E6", 0.07, 0.12)), ((1, 1.0), (2, 0.4), (3, 0.25)), 0.12, 9000.0),
      _cc_ui((("E5", 0.0, 0.03), ("C5", 0.06, 0.07)), ((1, 1.0),), 0.07, 1200.0),
      "Soft app",
      {"pair": "Both in one file, for an app: confirm, then cancel",
       "confirm": "Confirm or save in an app; soft, confirm only",
       "cancel": "Cancel or dismiss in an app; soft, cancel only"})


# ================================================================ success_ding
_DING = (hz("E6"), (1.0, 2.0, 2.757, 4.07), (1.0, 0.3, 0.14, 0.05), (0.164, 0.15, 0.12, 0.03))


@preset("success_ding", "Correct bell, single", "youtube", "signal", level=-21.0, heard="kept", use="A right answer in a quiz or video; one ding")
def success_ding_bell_single(rng):
    """A bright struck bell at E6, fitted to the sfx-kit's 'tone-ding-high' [M]: partials at 1319 Hz, 2.0x (12 dB down),
    2.757x (19 dB down, the free-bar ratio [S]) and 4.07x (30 dB down), the fundamental falling 53 dB per second and
    the next two only a little faster, behind a 5 ms broadband strike. Dry. No source describes a real quiz-show bell,
    so this is a designed 'ding'."""
    n = secs(1.0)
    y = bar(*_DING, n) + strike(n, rng, 800.0, 12000.0, 0.004, -12)
    return d.finish(y, tail_db=-55.0)


@preset("success_ding", "Correct bell, double", "youtube", "signal", level=-21.0, heard="kept", use="A right answer in a quiz or video; 'ding-ding'")
def success_ding_bell_double(rng):
    """The same bell struck twice on one pitch, 128 ms apart, the second a touch louder: the spacing and the single
    repeated note measured from the sfx-kit's 'success-ding-ding' [M]. The first strike keeps ringing under the second."""
    n = secs(1.0)
    one = bar(*_DING, n) + strike(n, rng, 800.0, 12000.0, 0.004, -12)
    return d.finish(d.layer([(one, 0, -1.5), (one, 0.128, 0)]), tail_db=-55.0)


@preset("success_ding", "Arcade two-note ting", "arcade", "signal", level=-21.0, heard="kept",
        use="Right answer or reward in a modern game; bright, metallic")
def success_ding_arcade_rise(rng):
    """Two glockenspiel-like bars (free-bar partials [S], decay constants 220, 120, 60 and 30 ms so it stays a short
    'ting' [I]) at E6 then B6, 110 ms apart, the second 2 dB louder, each with a 3 ms strike at 4 kHz, a faint high noise
    glint on the second, and a short room at 15%."""
    n = secs(1.3)
    parts = []
    for nn, at, g in (("E6", 0.0, -2), ("B6", 0.11, 0)):
        parts.append((bar(hz(nn), BAR, (1.0, 0.55, 0.35, 0.2), (0.22, 0.12, 0.06, 0.03), n) / 2.0 + strike(n, rng, 3000.0, 5000.0, 0.003, -16), at, g))
    k = secs(0.25)
    parts.append((d.widen(d.hp(d.noise(k, rng), 8000.0) * d.perc(k, 0.002, 0.2), rng, 0.6), 0.11, -24))
    return d.finish(d.reverb(d.layer(parts), t60=0.5, mix=0.15, bright=0.8, seed=int(rng.integers(1 << 30))), fade_out=0.1, tail_db=-55.0)


@preset("success_ding", "Soft bloom", "ui", "signal", level=-23.0, heard="kept", use="Task done or form saved in an app; gentle")
def success_ding_ui_soft(rng):
    """Not struck at all: soft sines with a 12 ms attack, G5 alone, then 90 ms later C6 and E6 together with a faint C7
    above, each fading in about half a second, low-passed at 5 kHz, small room. The `notify` and `chime` recipes are
    mallet hits; this has no hit."""
    def tone(nn, tau):
        n = secs(tau * 6.0)
        return d.fade(d.sine(hz(nn), n) * np.exp(-np.arange(n) / SR / tau), 0.012, 0.02)
    parts = [(tone("G5", 0.09), 0, -3), (tone("C6", 0.16), 0.09, 0), (tone("E6", 0.16), 0.09, -1), (tone("C7", 0.1), 0.09, -18)]
    return d.finish(d.reverb(d.lp(d.layer(parts), 5000.0), t60=0.4, mix=0.1, bright=0.6, seed=int(rng.integers(1 << 30))), fade_out=0.08, tail_db=-50.0)


@preset("success_ding", "SNES glockenspiel", "16-bit", "signal", level=-21.0, heard="kept",
        use="Item found or puzzle solved, SNES-style; echoing glockenspiel")
def success_ding_16bit_glock(rng):
    """The soft bell made brighter, E6, B6, E7, 90 ms apart, panned across, through the 32 kHz stage and a 128 ms echo
    with 0.45 feedback, so the notes repeat three or four times as they fade [S for the echo]."""
    parts = [(d.pan(snes.bell(hz(nn), bright=1.6), p), at, g) for nn, at, g, p in (("E6", 0.0, -2, -0.3), ("B6", 0.09, -1, 0.3), ("E7", 0.18, 0, 0.0))]
    return d.finish(snes.mix(parts, steps=8, feedback=0.45, mix=0.35), fade_out=0.05)


# ================================================================ wrong_buzzer
# A wrong-answer buzzer reads as two presses, short then long ("eh-ehhh"), not as one flat block: about 0.13 s on,
# 0.08 s off, 0.3 s on.
PRESSES = ((0.0, 0.13), (0.21, 0.31))


def presses(n, spans, attack=0.002, release=0.02):
    """A gate n samples long that is open for each (start s, length s) span, with soft edges so the cuts do not click."""
    g = np.zeros(n)
    for s, dur in spans:
        i = secs(s)
        k = min(secs(dur), n - i)
        g[i:i + k] = d.fade(np.ones(k), attack, release)
    return g


@preset("wrong_buzzer", "Soft boop-boop", "ui", "signal", level=-23.0, heard="kept", use="An error or invalid input in an app; gentle")
def wrong_buzzer_ui_soft(rng):
    """The gentle error (a harsh buzzer makes an app feel hostile): two rounded low notes, 220 Hz then 185 Hz, 150 ms
    apart, the second longer. Each is a triangle low-passed at 900 Hz with a quiet octave above so it survives a phone
    speaker. Fitted loosely to the sfx-kit's 'error-soft' [M: two falling notes, energy around 500 Hz, 0.57 s]. Rounder
    than the `error` recipe (detuned squares)."""
    parts = []
    for f, at, t60 in ((220.0, 0.0, 0.22), (185.0, 0.15, 0.4)):
        n = secs(t60 * 1.1)
        parts.append((d.fade((d.lp(d.triangle(f, n), 900.0) + 0.25 * d.sine(2 * f, n) + 0.1 * d.sine(3 * f, n)) * d.perc(n, 0.008, t60), 0, 0.02), at, 0))
    return d.finish(d.layer(parts))


@preset("wrong_buzzer", "Game Boy denied", "8-bit", "signal", level=-19.0, heard="kept", use="Not allowed or wrong, Game Boy-style; blunt double blat")
def wrong_buzzer_8bit_denied(rng):
    """The Game Boy Pokemon refusal sound [S]: two pulse channels at 25%-sounding width and full volume, register values
    1280 and 1025, which the console's formula turns into 171 and 128 Hz (a fourth apart); 4 frames on, 4 off, 15 on.
    The upper voice drops to 120 Hz halfway through the first burst (one step of its pitch sweep: a quarter of the
    register value [S, arithmetic on the sourced formula]). The formula puts that step 39 ms in; the toolkit changes
    pitch only on frame edges, so here it comes after two frames, about 33 ms."""
    return d.finish(chip.mix([("p25", [(170.7, 2), (120.5, 2), (None, 4), (170.7, 15), (None, 1)], {"vol": 15}),
                              ("p25", [(128.1, 4), (None, 4), (128.1, 15), (None, 1)], {"vol": 15})], machine="gb"))


@preset("wrong_buzzer", "NES raspy buzz", "8-bit", "signal", level=-19.0, heard="kept", use="Wrong answer in an 8-bit game; raspy double buzz")
def wrong_buzzer_8bit_nes_buzz(rng):
    """The NES noise channel in its 93-step mode [S], clocked at 8860 Hz so the loop repeats 95 times a second, which
    gives a rasping pitched buzz no pulse can make, over two 12.5% pulses at A2 and Bb2 (a semitone apart, beating).
    Constant volume, 8 frames on, 3 off, 14 on."""
    def two(note):
        return [(note, 8), (None, 3), (note, 14)]
    return d.finish(chip.mix([("buzz", two(8), {"vol": 12}), ("p12", two("A2"), {"vol": 10}), ("p12", two("Bb2"), {"vol": 9})]))


@preset("wrong_buzzer", "SNES brass bwomp", "16-bit", "signal", level=-19.0, heard="kept", use="Wrong or not allowed, SNES-style; two sagging brass notes")
def wrong_buzzer_16bit_snes(rng):
    """The sample-like brass played low as a two-note chord a tritone apart (D3 and Ab3), twice, 140 ms then 340 ms, each
    note bending down a semitone as it sounds (a sample loop plus a downward slide [I]), lightly overdriven, through the
    32 kHz stage and a 96 ms echo. A 'no' with a pitch, the way 16-bit menus did it."""
    line = play(snes.brass, [(("D3", "Ab3"), 0.14), (None, 0.12), (("D3", "Ab3"), 0.34)], bend=-1.0)
    return d.finish(snes.mix([(d.saturate(line * 0.5, 2.0), 0, 0)], steps=6, feedback=0.3, mix=0.22))


@preset("wrong_buzzer", "Arcade denied", "arcade", "signal", level=-18.0, heard="kept", use="Wrong or denied in a modern game; punchy double buzz")
def wrong_buzzer_arcade(rng):
    """Five saws spread 15 cents around 98 Hz over a 49 Hz square, the pitch drooping two semitones across the whole
    sound, a resonant low-pass at 2.5 kHz, 50 Hz roughness, widened, gated into the two presses so the second is lower
    than the first ('nuh-nooo'), each press with a boosted front edge."""
    n = secs(PRESSES[-1][0] + PRESSES[-1][1])
    tt = np.arange(n) / SR
    f = 98.0 * 2.0 ** (-2.0 / 12.0 * tt / (n / SR))
    y = sum(d.saw(f * 2.0 ** (c / 1200.0), phase=rng.uniform()) for c in (-15, -7, 0, 8, 15)) / 3.0 + 0.2 * d.square(f * 0.5)
    y = d.sweep(d.saturate(y * 0.7, 2.5), "lp", np.full(n, 2500.0), q=2.0) * (1.0 - 0.25 * (0.5 + 0.5 * np.sin(2 * np.pi * 50.0 * tt)))
    y = y + 1.2 * d.hp(y, 500.0)
    y = d.transient(y * presses(n, PRESSES, 0.002, 0.03), 1.6, 1.0)
    return d.finish(d.widen(y, rng, 0.35), tail_db=None)
