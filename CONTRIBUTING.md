# Contributing

The most useful thing you can send is a recipe for a sound this can't make yet. [PRINCIPLES.md](PRINCIPLES.md) says what is in bounds.

Working with a coding agent? [AGENTS.md](AGENTS.md) has the layout, the commands and the rules it should follow.

## Open problems

These were each tried more than once and failed when a person listened. [skills/sfx/references/mistakes.md](skills/sfx/references/mistakes.md) has the reasons in full.

- **Breaking glass.** A real bottle break is separate bounces with thin ringing lines. The attempts came out as one smear of noise.
- **Footsteps on grass, gravel and snow.** Wood, concrete and dirt work. The loose surfaces came out wet and close.
- **Distance.** There is no general way to move a sound further away, as a transform or a recipe setting: low-pass, blur, narrowing and more reverb laid over a finished sound together did not make it read as far away. A few presets were built far off from the start and kept, `siren_distant_city` (about 1.5 km) and `fireworks_display_distant` (0.6 to 1.2 km), each with one distance for every layer ([mistakes.md](skills/sfx/references/mistakes.md), 2).
- **An engine, a door, water drops.**
- **Weapons and blades in use.** Gun reloads and shell casings (9 takes), ricochets and bullet fly-bys (6), sword swings (10, one a physical model of the air along the blade) and sword clashes (8), in versions from realistic and film to anime, arcade, 16-bit and 8-bit. The realistic ones were fitted to recordings, matched them on band levels and decay times, and still failed: matching a spectrum and an envelope does not make a collision or a mechanism sound real (mistakes.md, 8). Stylised gunshots, lasers and arrows passed.
- **A low tom and a cymbal crash.** Ten toms, from an 808-style circuit to FM and acoustic models, and three crashes (an 808-style circuit, FM, metal partials over noise bands). Real toms fall in pitch much further than a tidy model gives them (mistakes.md, 9).
- **Coins falling.** Nine takes: coins dropped and bouncing, a handful poured on a pile, a slot-machine payout, glitter made of coin rings. A small coin rings mostly at 8 to 9 kHz, higher than the first research said. A single coin works.
- **A sustained energy beam.** Ten takes, arcade and film, each as a start, a held body and an end. Short lasers pass.
- **Anime sounds.** A blade glint, the "pon" pop-in, a freeze-frame impact, a dash, an energy beam and a zoom-in shock, two to three takes each. Few sources give numbers for this vocabulary, so most were guesses, and a near miss on a sound everyone knows is heard at once (mistakes.md, 13).
- **Crowds and frogs.** Seven crowd murmurs (nine to seventy synthesized voices, tone murmurs, speech-shaped noise) were rejected; breath and consonant noise made the voices worse. What did pass is a sung choir made only of plain tones, which is also the approach to try next for a murmur (mistakes.md, 6), and a short crowd "ooh" and "aah", kept as a gag rather than as people. Frog choruses failed in three rounds: one layer sat in a small hard room while the rest was outdoors, and the high squeaks and chitters were too loud and too frequent (mistakes.md, 2).

If you know how one of these is built, that is the place to start.

## A recipe

A recipe is a Python function, usually about twenty lines, in `skills/sfx/scripts/`. `tick` in `sfx_recipes.py` is a good one to read first.

1. Write the function with the `@recipe` decorator: its family, what it is, when to use it, and every parameter with its meaning. That text is what an agent reads to choose the sound, so write it for someone who can't hear.
2. Build it from layers (low, body, attack, tail), one job per layer, with the building blocks in `sfx_dsp.py`.
3. Give it a level in `LEVELS` and end it with `d.finish(...)`.
4. Return `(signal, {mark: seconds})` if the moment that belongs on the frame is not the first sample.
5. The same seed and parameters must give the same samples. Take randomness only from the `rng` you are handed.

## A preset

A preset is one exact sound that a person listened to and kept, filed by the job it does and the world it belongs to. If you have made a sound and listened to it, it can become one: [AGENTS.md](AGENTS.md) has the steps. A sound nobody has heard is not a preset.

## Before you open a pull request

- **Fit real-world sounds to a real recording.** Run `sfx.py compare yours.wav real.wav` and `sfx.py spec` on both, and look at the two pictures side by side. Sounds built from a model alone nearly always failed; sounds fitted to a recording passed.
- **Listen to it**, and say in the pull request what you compared it with. Numbers find faults. They don't tell you a sound is good.
- **Don't add audio files.** The repository contains none, and that is the point. Measured numbers (loudness curves, like `scripts/data/`) are fine; say what recording they came from and its licence.
- **Don't add dependencies.** numpy and scipy only.
- Run the tests: `uv run skills/sfx/tests/test_sfx.py` (one to three minutes, no network). Add a test for a new recipe's sync point if it has one.

Bug reports are welcome too: the command you ran, what you got and what you expected.
