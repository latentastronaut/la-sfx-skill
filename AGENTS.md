# Notes for coding agents

This repo is **sfx**, a Claude skill that makes sound effects with code (numpy and scipy only). If you are an agent helping someone contribute, read this first, then [PRINCIPLES.md](PRINCIPLES.md) and [CONTRIBUTING.md](CONTRIBUTING.md). `CLAUDE.md` points here, so every agent reads the same file.

## You cannot hear

This is the rule everything else follows from.

- Never say a sound is good, and never pick between takes. `check` and `spec` find faults; they don't tell you a sound is right. Make candidates, build the audition page (`sfx.py audition <folder>`), and let the person listen.
- Before a person hears a new real-world sound, fit it to a reference: `sfx.py compare yours.wav reference.wav`, then `sfx.py spec` on both and look at the two pictures side by side. Sounds built from reasoning alone nearly always failed when someone listened.
- A flag from `check` means "a person should listen for this". It is not a verdict.

## Layout

| Path | What it is |
|---|---|
| `skills/sfx/SKILL.md` | What Claude reads when it uses the skill. Its description decides when the skill is picked, so treat edits to it as behaviour changes. |
| `skills/sfx/references/` | Timing, sound design, the ambience method, where free sounds can be had, `worlds.md` (what each world allows, and the presets in each), and `mistakes.md`: what a model gets wrong by instinct. Read that one before changing a sound. |
| `skills/sfx/scripts/sfx.py` | The command line. |
| `skills/sfx/scripts/sfx_presets.py` | The preset registry (`sound()` and `@preset`), the jobs and worlds (`JOBS`, `WORLDS`) and `render_preset`. |
| `skills/sfx/scripts/presets/` | The presets, one module per set of sounds (game menus, YouTube hits, ambiences...). No `__init__.py`: `sfx_presets.py` loads the folder as a namespace package. |
| `skills/sfx/scripts/sfx_recipes.py` | The recipe registry (`@recipe`), the levels (`LEVELS`) and the core recipes. The other `sfx_*.py` files register more recipes by kind. |
| `skills/sfx/scripts/sfx_bfxr.py` | The `chip` recipe: a port of Bfxr and Bfxr2. `skills/sfx/THIRD_PARTY.md` carries the licence notices of the code it is ported from (Apache-2.0 and MIT). |
| `skills/sfx/scripts/sfx_chip.py`, `sfx_snes.py`, `sfx_megadrive.py`, `sfx_notes.py`, `sfx_bars.py` | The world toolkits presets share, so every sound in a world comes from one machine: NES and Game Boy channels as a small tracker; the Super Nintendo's colour and echo; Mega Drive FM and its gritty converter; note names and lines of notes; struck bars and bells. |
| `skills/sfx/scripts/sfx_dsp.py` | Building blocks: oscillators, noise, filters, reverb, stretch, loudness, WAV writing. |
| `skills/sfx/scripts/sfx_fx.py`, `sfx_check.py`, `sfx_sources.py` | Transforms; measurements and the spectrogram; the only code that touches the network (`find`, `fetch`). |
| `skills/sfx/scripts/data/` | Measured loudness curves for `footsteps` and `stream`. `tools/measure/` has the scripts that made them. |
| `skills/sfx/tests/test_sfx.py` | The tests. CI runs them on pushes to `main` and on pull requests. |
| `tools/worlds_md.py` | Writes the preset lists in `references/worlds.md` from the registry (`--check` only says whether they are current; a test checks too). The prose around them is edited by hand. |
| `tools/verify_presets.py` | Checks that every preset still renders the exact samples a person kept, against the listening record in `lab/out/`, which is not in the repository. A maintainer tool, not a test. |
| `.claude-plugin/` | The plugin and its one-skill marketplace. |
| `assets/` | The banner, social preview and icon; `assets/src/` draws them. |

## Commands

```
uv run skills/sfx/tests/test_sfx.py                       # all tests, one to three minutes, no network
SFX_TEST_PRESETS=all uv run skills/sfx/tests/test_sfx.py  # the same, rendering every preset instead of one take of each sound
uv run skills/sfx/scripts/sfx.py list                      # every recipe, transform and preset
uv run skills/sfx/scripts/sfx.py list --job jingle --world 16-bit   # the presets for one job in one world
uv run skills/sfx/scripts/sfx.py list riser                # one entry with its parameters (or a preset's job, world and marks)
uv run skills/sfx/scripts/sfx.py make riser seconds=2 --out /tmp/try
uv run skills/sfx/scripts/sfx.py make level_up_16bit_bells --out /tmp/try
uv run skills/sfx/scripts/sfx.py check /tmp/try/*.wav
uv run skills/sfx/scripts/sfx.py spec /tmp/try/riser_v001.wav
uv run tools/worlds_md.py                                  # after adding, removing or refiling a preset
```

Use `uv run`; each script declares its own dependencies. Render test sounds into a scratch folder with `--out`, not into the repo.

## Rules for a change

- **numpy and scipy only.** No new dependencies, no models, no API keys.
- **No audio files in the repo**, including test fixtures. Measured numbers are fine; say where they came from.
- **Same seed and parameters, same samples.** A recipe takes randomness only from the `rng` it is handed. Never call the global random functions or the clock.
- **The sync point is computed, not measured.** A recipe whose sync point is not its first sample returns `(signal, {mark: seconds})`, with the first mark as the sync point, worked out from the parameters.
- **Write the registry text for someone who can't hear.** A recipe's `about`, `use` and each parameter's description are what an agent reads to choose and set a sound. Give useful values in the text ("0.3 tight, 4 huge").
- **Give every recipe a level** in `LEVELS` and end it with `d.finish(...)`.
- **The network stays in `sfx_sources.py`.** Nothing else may open a connection. `fetch` records each sound's source, author and licence beside the file.
- **Nothing is overwritten.** Output files are versioned (`name_v001.wav`); `write_wav` and `spectrogram` refuse to replace a file, and `spec` and `audition` take the next free name (`name.spec_v002.png`, `audition_v002.html`). `--name` is a plain file name, never a path.
- **A new recipe with a sync point gets a test** for that point.
- **Keep the counts true.** If you add or remove a recipe, transform or preset, update the numbers in `README.md`. Rerun `tools/worlds_md.py` after any change to the presets.
- **Code style:** follow the file you are in. Long lines are used here on purpose; comments say why, not what.

## Adding a preset

A preset is a sound a person has listened to and kept. You cannot hear, so you cannot make one on your own: write the sound, render it, and have a person listen to that exact file. A sound nobody has heard never becomes a preset (principle 4).

1. Write it as a function `(rng) -> signal`, or `(rng) -> (signal, {mark: seconds})` when its sync point is not the first sample, in the module of `skills/sfx/scripts/presets/` that holds its kind of sound, or a new one. Build it with the world's toolkit where there is one (`sfx_chip` for 8-bit, `sfx_snes` or `sfx_megadrive` for 16-bit), so it sounds like the rest of its world. Take randomness only from the `rng`.
2. Name the sound once with `sound(id, title)`, then register the take with `@preset(id, take, world, job, use=..., level=..., heard="kept")` (and `loops=True` for a seamless loop). The function's name starts with the sound id and is unique. `use` says in a few plain words what a person reaches for it to do; the docstring says how it is made, marking what a source states [S], what was measured on a recording [M], what is remembered and unchecked [K] and what is a guess [I].
3. The person listens to `make <name> --seed 1` at its level and keeps it or not. Seed 1 and the level are then part of the kept sound: a later change that alters those samples needs a new listen. Maintainers check this with `tools/verify_presets.py`.
4. Run `uv run tools/worlds_md.py` and the tests. In the pull request, say who listened and what the sound was compared with.

## What not to attempt without a person

These have each failed more than once when listened to, in every world they were tried in: breaking glass, footsteps on grass, gravel or snow, engines, doors, water drops, a general way to move a sound further away (a transform or a recipe setting), a low tom, a cymbal crash, coins falling, gun reloads and shell casings, ricochets and bullet fly-bys, sword swings and sword clashes, a sustained energy beam, several anime sounds (a blade glint, the "pon" pop-in, a freeze-frame impact, a dash, an energy beam, a zoom-in shock), crowd murmur and frog choruses. They are the open problems in CONTRIBUTING.md. An attempt is welcome, but it needs a reference to fit to and a person to listen before it goes in a pull request. The presets that are far off, `siren_distant_city` (about 1.5 km) and `fireworks_display_distant` (0.6 to 1.2 km), were built far from the start, with one distance for every layer (`skills/sfx/references/mistakes.md`, 2).

## Releases

sfx is released as numbered versions, tagged on GitHub as `vX.Y.Z`. The version lives in two places that must agree: `VERSION` in `skills/sfx/scripts/sfx.py` and `version` in `.claude-plugin/plugin.json` (a test checks). Every rendered file's sidecar records it.

A release may change how any sound is made. There is no backward compatibility between releases: the same request gives the same samples within one release only (see [PRINCIPLES.md](PRINCIPLES.md)). Do not add flags or code paths to keep an old version's sound; the old release is the way to get it. While the version is `0.x`, each minor number (0.2, 0.3) is a release that may change sounds.

To release: bump both numbers in one commit on `main`, then tag that commit with an annotated tag (`git tag -a v0.3.0 -m "..."`) saying what changed, and push the tag.

## Pull requests

Say what you compared the sound with and who listened. Run the tests. Keep a pull request to one recipe or one fix.
