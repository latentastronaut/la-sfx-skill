---
name: sfx
description: Make any non-musical, non-speech sound for a project, locally with code and no API keys, and put it on the exact frame. Use this whenever the user wants a sound on a moment or under a scene, even when they never say "sound effect": "a build-up and a hit on the title", "a pop on each bullet", "what sound should go on this lower third", "rain under the narration", "make the video feel more polished". It starts from hundreds of sounds a person has heard and kept, filed by job and world: 8-bit, 16-bit and arcade game sounds, UI and app sounds, YouTube commentary-edit dings, booms and record scratches, anime and cartoon sounds, horror, sci-fi and fantasy, retro tech (modem, TV static, tape stop), sirens, bells, ambiences. Its recipes fit a length or a key: hits, risers, braams, whooshes, typing, countdowns, alarms, phone tones, glitches, heartbeats, clocks, rain, fire, wind, sea, crickets, vinyl crackle, a brook, thunder, explosions, sparks, pouring and footsteps on wood, concrete or dirt; and it makes Bfxr and sfxr-style chip sounds. For real things it cannot make (glass, doors, engines, crowds, animals, other footsteps) it finds a free recording. Also for SFX, sound design and foley; sounds synced to cuts, titles, animation or music, or made in variations; editing their own sound (reverse, pitch, stretch, loop); or a free sound from the web, even from a named site such as Freesound. Not for music or songs, speech or voices, word timestamps, or model-generated sound (ElevenLabs and the like).
---

# SFX

One script, `scripts/sfx.py`, run with uv. It needs numpy and scipy (uv fetches them) and nothing else: no key, no model, no account. Only `find` and `fetch` touch the network. ffmpeg is optional, for reading files that are not WAV.

It offers four things, in the order to reach for them:

- **Presets**: sounds a person listened to and kept, each one exact sound with no parameters, filed by the **job** it does and the **world** it belongs to.
- **Recipes**: sound makers with parameters, for tuning a sound (to a key, a length, a setting a preset lacks) and for sounds with no preset. Compounds are recipes built round one sync point; `chip` is all of Bfxr.
- **Transforms** (`fx`): reshape a sound file the user already has.
- **Found recordings** (`find`, `fetch`): for what the skill cannot make.

```
uv run scripts/sfx.py list --job accent --world youtube   the presets for one job in one world, with what each is for
uv run scripts/sfx.py list --sound ding_text             every kept take of one sound, across worlds
uv run scripts/sfx.py list ding_text_glock_bar           one preset: its job, world, level, length and sync point
uv run scripts/sfx.py make ding_text_glock_bar           seed 1 is the exact sound that was kept
uv run scripts/sfx.py list                               every recipe, compound, transform and preset
uv run scripts/sfx.py list riser                         a recipe: when to use it, its level and its parameters
uv run scripts/sfx.py make riser seconds=2 root=A2
uv run scripts/sfx.py make riser_hit lead=1.5            a compound: the hit is exactly 1.5 s into the file
uv run scripts/sfx.py make chip preset=laser --variations 4   four presses of Bfxr's Laser button
uv run scripts/sfx.py make tick --variations 6 --vary 0.15
uv run scripts/sfx.py make rain seconds=12 --events      the sidecar lists every drop's time, to draw the picture from it
uv run scripts/sfx.py lay cues.json                      put sounds on a timeline, each sync point on its event
uv run scripts/sfx.py fx boom_from door.wav drop=-18
uv run scripts/sfx.py find whoosh                        free sounds, no key (a CC0 kit, Wikimedia Commons)
uv run scripts/sfx.py fetch kit:whoosh-fast-hard
uv run scripts/sfx.py check sfx/*.wav                    measurements and flags
uv run scripts/sfx.py spec sfx/riser_v001.wav            a spectrogram picture you can Read
uv run scripts/sfx.py compare mine.wav real.mp3          how a made sound differs from a real recording, in numbers and words
uv run scripts/sfx.py audition sfx/                      a local page for the user to listen, keep and kill
```

Run it from the project root. Output goes to `./sfx/` (or `--out`) as `name_v001.wav` (48 kHz, 24-bit, stereo) with a `name_v001.json` sidecar holding the preset or recipe, parameters, seed and measurements. The same seed and parameters give the same sound.

## Rules

0. **Timing comes first.** A sound on the wrong frame is a wrong sound. Before making anything, get the time of each event from the project (frame numbers, cut times, word times), never from a guess. Fit each sound's length to the time available, and place it by its sync point: file start = event time minus `sync.at`. Every `make` prints the sync point and writes it to the sidecar; `lay` does the placing. Read `references/timing.md` before placing anything. Don't render a lead-in (a riser, a swell, a whoosh into something) on an assumed time: its length depends on the event's time and the room before it, so get those first.
1. **You cannot hear. The user can.** `check` and `spec` find faults; they do not tell you a sound is good. Never call a sound good, and never pick between takes for the user. Make a few candidates that differ in a real way, build the `audition` page, give the user its `file://` link and let them choose. Tell them in one line per group what they are comparing and what to listen for; a pile of unexplained sounds gets rejected. A preset was heard and kept by a person; a recipe at settings nobody has heard, or anything built new, is a guess, and you say so.
2. **Never overwrite or delete a sound.** Every render gets the next version number. Fetched files are kept. Don't pass `ffmpeg -y`.
3. **Read `references/mistakes.md` before designing or changing a sound.** It lists the choices a model makes by instinct that a listener rejected (reverb outdoors, layers at different distances, air noise too loud in a bed, synthetic voices, sub-heavy hits that vanish on a phone, mixing worlds), each with its rule.
4. **Fit real-world sounds to a real recording before the user hears them.** When you build or tune anything that exists in the world (weather, fire, water, machines, crowds), fetch a recording of it, run `compare`, and fix what it reports. Then put the recording first on the audition page. Check the recording for other sounds first (a crowd, traffic). Tuning by reasoning alone, and building from a published model alone, both failed here; `references/ambience.md` has the method and what it found.
5. **Read `list <name>` before using a preset or a recipe.** It says what the sound is for, how it syncs to picture and, for a recipe, what each parameter does. Unknown parameters are errors.
6. **Record where fetched sounds came from.** `fetch` writes the source page, author and licence into the sidecar. Don't filter by licence and don't lecture: record it, and tell the user in one line when a fetched sound needs attribution (the sidecar says `attribution_required`).
7. **Search the web slowly.** Wikimedia rate-limits anonymous tools: a few requests a minute, and it sometimes refuses downloads for a while (the Internet Archive is the fallback, `references/sources.md`). Don't loop over searches. The kit's catalogue is cached after the first use and then searches offline.
8. **There is no general way to move a sound further away.** No transform does it, and no recipe setting does it in general (`thunder` and `explosion` have a `distance` setting that applies to those two only). A distance model laid over finished sounds (low-pass, blur, narrowing, more reverb) was rejected by ear: a far stream sounded muffled and close at once, and footsteps down a hall drowned in echo. Don't fake distance with a low-pass or the `room` transform. A few presets were built far off from the start, with one distance for every layer (`mistakes.md`, 2), and kept: `siren_distant_city` (about 1.5 km) and `fireworks_display_distant` (0.6 to 1.2 km). If a sound must be far off and no preset is, say the skill can't place it there and lower its level in the mix.
9. Flags from `check` mean "a person should listen for this", not "rejected". CLICK is expected on sounds made of sudden edges (`glitch`, `static`, `clock`, crackling fire, Bfxr sounds). Fix the ones that are plainly faults (CLIP, CUT_HEAD, CUT_TAIL, DC, PHASE, LEAD_SILENCE on a hit) before the user hears the sound.

## Choosing a sound: job, world, presets

The user says what is happening ("a sound when the coin is collected", "something for the reveal"). Find two or three kept sounds that fit, as starting points they can then tune or match to their piece.

1. **Work out the job** of each moment: `accent` (punctuates one moment), `transition` (carries the viewer from one thing to the next), `feedback` (answers something the user or player did), `signal` (a meaning by convention: an alarm, a right or wrong answer), `foley` (a thing in the picture), `bed` (under a scene, usually a loop) or `jingle` (a few notes that say something: level up, game over).
2. **Work out the world** of the piece: `8-bit`, `16-bit`, `arcade`, `ui`, `youtube`, `anime`, `cartoon`, `cinematic`, `sci-fi`, `fantasy`, `horror`, `retro-tech` or `realistic`. Take it from the project: what it is (an NES-style game, a commentary edit, an app, a trailer), its music, the sounds it already uses. If that doesn't settle it, ask once, naming the two or three likely worlds in a few words each. Then keep every sound in the piece inside that world unless the user asks otherwise (`mistakes.md`, 12). `references/worlds.md` says what each world allows and lists its presets.
3. **List the presets**: `list --job <job> --world <world>`. If none fits, try the neighbouring job (a ding can be an accent or a signal) and `list --sound <id>` for the same sound in other worlds. Read `list <preset>` for its length and sync point.
4. **Offer two or three that differ in a real way**: a glockenspiel bar against a desk bell, not three takes of one sound. `make` each, build the audition page, and say in a line what each is. `--variations` gives other takes of a preset that has randomness in it; one that has none comes out the same every time.
5. **Then time and place them** (the workflow below).

A preset has no parameters. When the user keeps one but it must be changed (in the music's key, an exact length, darker, a longer tail), make the change with the recipe for that kind of sound and say it has not been heard at those settings. The Bfxr presets (`chip_*`) can be tuned exactly: their settings are in `scripts/presets/bfxr_buttons.py` (Bfxr's Copy text for each button press), and `make chip paste=<that text> frequency=0.4` changes one setting and keeps the rest.

## Which route

| The need | Route |
|---|---|
| A sound for a moment, in the piece's world | A preset (above). |
| A preset changed, or a sound no preset covers but a recipe does | `make` a recipe; `list <name>` for its parameters. Pitched recipes take `root=` as Hz or a note name (`A2`, `C#4`); tune them to the music. |
| A lead-in and its payoff, or several sounds that belong to one moment | `make` a compound (below). One file, one sync point, exact to the sample. |
| A retro game sound with no preset, or a sound made the Bfxr or sfxr way | `chip`: `preset=` presses one of Bfxr's buttons (pickup, laser, explosion, powerup, hit, jump, blip, random), `paste=` takes a sound copied out of Bfxr or Bfxr2, and every Bfxr slider is a parameter. `retro` is a smaller sfxr-style recipe. |
| A sound in a world with no preset and no recipe for it | Build it from the world's description in `worlds.md`, with the world's toolkit where it has one (`sfx_chip`, `sfx_snes`, `sfx_megadrive`), and tell the user it has not been heard. |
| A real, recognisable thing no preset or recipe covers, anything in the list below, or the user asks for a found sound | `find <words>`, then `fetch` (no key needed). Say plainly that it is a found recording, and what it is, before the user hears it. Quality on Wikimedia Commons is uneven, so offer two or three. |
| A stock version of a standard video or UI sound, when the user wants one or a sound was rejected | `find <words> --source kit`, then `fetch`: 320 designed CC0 sounds with sync points. |
| The user asks to change a sound they have: reverse, pitch, stretch, loop, add a room, turn it into a riser, boom, whoosh or drone | `fx` a transform (`list` shows them). Only on request: transformed recordings are hit and miss, so don't offer them unprompted. |
| Speech, music, or a sound nothing here can make or find | Say so. Other skills cover speech and music; a model-generated effect is the user's call (it may cost money). |

## What it can't make yet: fetch a recording

Every attempt at these was rejected by ear, in every world it was tried in. Don't synthesize them; `find` and `fetch` a recording:

- breaking glass; footsteps on grass, gravel or snow; engines; doors; water drops
- a low tom; a cymbal crash; coins falling (a "money shimmer")
- gun reloads and shell casings; ricochets and bullet fly-bys; sword swings and sword clashes
- a sustained sci-fi energy beam (short lasers are presets)
- in anime: a blade glint, the "pon" pop-in, a freeze-frame impact, a dash, an energy beam, a zoom-in shock
- crowd murmur and other real voices (`mistakes.md`, 6); frog choruses

The synthetic crowd "ooh" and "aah" presets are stand-ins for a gag; when people must sound real, fetch a recording. For collisions between real objects, bodies, cloth and crowds, fetch first and offer synthesis second, as a guess (`mistakes.md`, 8). In a stylised world where a recording would not fit (a sword in an 8-bit game), say there is no kept sound for it; a `chip` take is then a guess and is called one. Nor can a sound be moved further away (rule 8). These are open problems (`CONTRIBUTING.md` in the repository).

## Compounds

A compound is several recipes on one timeline, built around one sync point. `lead` is the time before the event; the event is then exactly `lead` seconds into the file. Use one instead of placing a riser and a hit separately: two files placed by hand drift apart.

| Compound | The moment | Sync point |
|---|---|---|
| `riser_hit` | The one big reveal: a title card, a before/after, the main section starting | `hit`: the cut, or the frame the title lands |
| `riser_drop` | A reveal that falls away instead of banging: slow motion, a serious turn | `drop`: the cut |
| `swell_hit` | A harder lead-in (the hit's tail reversed): trailers, tech, a dramatic word | `hit` |
| `whoosh_hit` | Something flies in and lands: a title slam, a card dropping, a punch-in zoom | `hit`: the frame it stops |
| `swish_pop` | Something small slides in and settles: text, icons, lower thirds. Safe to repeat | `pop`: the frame it settles |
| `reveal` | "Here it is": the result, the finished thing | `reveal`: the first frame it is visible |
| `logo_sting` | The channel ident, the same in every video | `hit`: the frame the logo is fully formed |
| `pop_run` | List items appearing one by one (`times=` takes each item's time) | `pop1`, `pop2`, ... |
| `typing` | Text typing onto the screen (`seconds=` the time it takes) | `start` and `enter` |
| `count_up` | A number running up to its value | `land`: the frame the number stops |
| `countdown` | "3, 2, 1, go": beeps on exact times | `go`, and `beep1`, `beep2`, ... |
| `glitch_cut` | A hard digital scene change: a stutter that runs up to the cut and stops dead on it | `cut` |
| `rewind` | "Let's go back": tape winding down to a dead stop | `stop`: the frame the rewinding stops |
| `time_skip` | "Two hours later": a whir and speeding clock, landing on a pop | `land`: the frame normal speed resumes |

## Recipes worth knowing

`list` shows them all and `list <name>` the details. Their defaults were tuned by ear over several rounds and are the settings to start from; other settings are candidates, so say so and audition them.

- **Ambiences (seamless loops):** `rain`, `fire` (a campfire), `wind` (with an optional howl), `room` (room tone, very quiet on purpose), `bed kind=hum`, `ocean`, `crickets` (`count=1` for the lone cricket of an awkward silence), `vinyl`, `stream` (a close brook; there is no far one). Repeat the loop for the length of the scene and fade it in and out in the edit. Rain, fire and wind were fitted to field recordings (`references/ambience.md`).
- **Big events:** `thunder` and `explosion`. For a storm, loop `rain` and `wind` and lay `thunder` on top with `lay`.
- **Trailer sounds:** `braam` (`lead` makes it rise into the hit) and `pass_by` (a slow heavy sweep by default; `seconds=0.45 speed=0.9 weight=0.2` for a quick swing).
- **Pulses on exact times:** `heartbeat` (a mark per beat, at a set tempo), `clock` (a mark per tick), `countdown`.
- **Real things that passed:** `spark`, `arc` (electrical arcing), `pour` (liquid into a vessel; `full` mark; slightly synthetic), `footsteps` (`surface=wood` best, `concrete` and `dirt` weaker; a mark per step).
- **Other settings heard and kept:** `impact boom=0.5` to `1` (a slam) and `impact boom=1 weight=1 tail=3` (the biggest); `riser_hit lead=4 weight=1 tail=3.5` (a trailer build); `swish_pop lead=0.12 swish=0.3` (tight); `braam lead=1.2`, `braam seconds=0.3 tail=2` (a stab), `braam growl=0.15 drive=0.15` (smooth); `heartbeat pitch=36 depth=1`; `clock pitch=1100` and `clock gap=0.25 pitch=3400`; `rain amount=0.15 drops=0.7`, `rain amount=0.95 drops=0.2`, `rain dull=0.8`; `ocean amount=0.9 foam=0.8` (heavy surf); `crickets count=1`, `4` and `6`; `arc amount=0.1` (steady), `amount=1` (sputtering), `mains=50`; `pour seconds=7 size=1` (a jug); `vinyl wear=0.1` to `0.15`; every `kind=` of `alarm`, `phone`, `scifi`, `cartoon` and `retro`.
- **Settings that failed by ear:** a sharp, bright `click` (`pitch=2400 soft=0.3`); a noisy `downlifter`; `impact` with `bright` or `punch` above about 0.3 (a toy); `boom=0` after a lead-in (the hit turns into a tom); `whoosh` with `hi` above about 2500 or a high `sharp` (too much in the highs); a loud `swish_pop` swish (`swish=0.9`); `reveal` or `logo_sting` with an added thud, glitter or a major chord; a slow, deep `typing`; `rewind stop` above 0; a faint `wind` howl (heard as a fault: use 0, or 0.6 to 0.9); `fire` with `crackle` above about 0.7 or `pops` above 0.5; `pass_by` near 1 s at middling speed (it sounds inside a tube); `vinyl wear` near 0.9; `stream bright=1`; turning `room` up.

Timing, frames, cue sheets: `references/timing.md`. What works generatively and what doesn't, with reasons: `references/sound-design.md`. What sound goes where in a video, podcast, game or app: `references/inventory.md`. Worlds, jobs and the presets in each: `references/worlds.md`. Where an agent can get sounds with no key, and which sites block it: `references/sources.md`. How the ambiences are built and how to build another: `references/ambience.md`.

## The workflow

1. **List the moments** that need sound, each with its exact time or frame, the time available before it (since the last cut or the end of the last spoken line), and how big it should feel. Get the frame rate. A sound marks a change on screen; no change, no sound. `references/inventory.md` has the usual moments by medium.
2. **Choose the sound** for each by job and world (above). Reuse: one sound per kind of event, everywhere in the piece.
3. **Make candidates to fit.** Pick presets whose length fits the time in step 1; for a recipe, set `lead`, `seconds` or `times` from those times, not from the defaults, and for a pitched recipe work out the music's key and pass `root=`. For anything repeated (clicks, footsteps, coins), render `--variations 5` (with `--vary 0.15` on a recipe; it never changes timing) and rotate the takes; `lay` places each take by its own sync point.
4. **Check them.** `check` every file; `spec` and Read the picture when the shape matters (a riser must grow to its end, a hit must be at the very start, a whoosh must peak where the motion peaks). Fix faults. For a real-world texture, `compare` it with a recording.
5. **Audition.** `audition <folder>` and give the user the link it prints (a page already in the folder is kept, so a new one is `audition_v002.html` and so on). They press K, M or X per sound and can copy the verdicts back to you. Wait for them.
6. **Place the keepers.** Write a cue sheet (each file and the time or frame of its event) and run `lay`; it puts each sync point on its event and writes one track to drop at 0:00. Read its report against your list of moments. Sounds are rendered at mix-ready levels on one scale (see `list <name>`), so they sit together and under a voice without level changes; `--level peak` gives full-scale files instead (game engines usually want those).
7. **The user watches it.** Timing that measures right can still feel wrong against the picture. Move things by frames on their word.

## What listening has taught

These held across many rounds. Apply them to anything new; `references/mistakes.md` has the rest.

- **Code is the original for some sounds and an imitation of others.** Game feedback, jingles, tape and edit effects, sirens, bells, drones and interface sounds were kept three times in four. Collisions, bodies, weapons and crowds were fitted to recordings, matched them on every measure, and were still rejected.
- **Dark, low and unpitched reads as cinematic; bright and pitched reads as a toy.** A sine with a fast pitch drop is a drum. A ringing sine is a note, a chime or a laser.
- **Steady noise is static.** A place is recognised from many separate events over a moving bed, never from a band of noise.
- **No patterns.** Evenly spaced surges sound like a clock, three equal knocks like triplets. Real events cluster, pause and vary, and each has its own place in width and depth.
- **A faint layer is heard as a fault.** A layer is clearly there or it is out.
- **Endings matter.** A sound stopped while still audible is heard as cut off; let it fall to silence.
- **Listeners count and compare.** When the user describes a rhythm or a balance, measure the reference the same way (list the events, in order) before changing anything.
- **Look at the spectrograms side by side.** Band statistics and an AI listener both passed attempts at glass, footsteps and a stream that a person rejected at once; one look at the two spectrograms showed why. `spec` the reference and the candidate and Read both before any audition.
- **A reference can be bad.** Free recordings vary a lot. Ask the user which reference they accept before fitting to it.

## What lives where

- `scripts/sfx.py` (command line); `sfx_presets.py` (the preset registry, jobs and worlds) and `presets/` (the presets, one module per set of sounds); `sfx_recipes.py` (the recipe registry and levels) with the recipes by kind in `sfx_compound.py`, `sfx_signals.py`, `sfx_ambience.py`, `sfx_events.py`, `sfx_cinematic.py`, `sfx_world.py`, `sfx_more.py` and `sfx_measured.py` (footsteps and stream, from loudness curves in `data/`); `sfx_bfxr.py` (the `chip` recipe, a port of Bfxr; licences in `THIRD_PARTY.md`); the world toolkits `sfx_chip.py` (NES and Game Boy channels), `sfx_snes.py`, `sfx_megadrive.py`, `sfx_notes.py` (notes and lines of notes) and `sfx_bars.py` (struck bars and bells); `sfx_fx.py` (transforms); `sfx_dsp.py` (building blocks); `sfx_check.py` (measurements, flags, spectrogram); `sfx_sources.py` (find and fetch).
- `tests/test_sfx.py`: `uv run tests/test_sfx.py`, one to three minutes, no network.
- To add a recipe: a function with the `@recipe` decorator (family, what it is, when to use it, parameters with their meaning), a level in `LEVELS`, `d.finish(...)` at the end, and `(signal, {mark: seconds})` if its sync point is not the first sample; compare it with a reference sound (`compare`, `check`, `spec`) before the user hears it. A preset is only ever a sound a person has heard and kept.
