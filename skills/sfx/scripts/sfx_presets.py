"""Presets: sounds a person has listened to and kept, each filed by the job it does and the world it belongs to.

A preset is a function (rng) -> signal, or (rng) -> (signal, {mark: seconds}) when its sync point is not the first
sample, registered with @preset. It has no parameters: it is one exact sound, and `make <preset> --seed 1` gives the
very samples the listener kept (`tools/verify_presets.py` checks that). Other seeds give other takes of it, which is
what `--variations` is for; a preset that draws nothing from its rng sounds the same at every seed.

The presets live in `presets/`, one module per set of sounds, imported here as a namespace package (the folder has no
__init__.py). Each module names its sounds with `sound(id, title)` and then registers presets of them. Its helpers are
its own or come from the world toolkits (`sfx_chip`, `sfx_snes`, `sfx_megadrive`, `sfx_bars`, `sfx_notes`).
`references/worlds.md` describes each world and job and lists the presets in each.
"""
import importlib
from pathlib import Path

import numpy as np

import sfx_compound  # noqa: F401  (registers every recipe, so a preset can be checked against their names)
import sfx_dsp as d
import sfx_recipes
from sfx_dsp import SR

# The job a sound does in an edit, a game or an app.
JOBS = {
    "accent": "punctuates one moment: a ding on text, a tom, a boom, a sparkle",
    "transition": "carries the viewer from one thing to the next: a whoosh, a riser, a tape stop",
    "feedback": "answers something the user or player did: a click, a coin, a menu move, a hurt",
    "signal": "carries a meaning by convention: an alarm, a ring, a right or wrong answer, a bleep",
    "foley": "is a thing in the picture: footsteps, a camera shutter, a sword, a pour",
    "bed": "sits under a scene, usually as a loop: rain, room tone, a drone, a machine hum",
    "jingle": "a few notes that say something: level up, game over, ta-da",
}
# The world a sound belongs to, as what the world allows. A piece keeps to one world (references/worlds.md).
WORLDS = {
    "8-bit": "NES, Game Boy and early home-computer chips: pulse waves at a few widths, a stepped triangle and noise, pitch and "
             "volume changing once per video frame; mono and dry, no reverb",
    "16-bit": "Super Nintendo and Mega Drive: short sample-like instrument tones at 32 kHz with a soft top and the console's "
              "echo (SNES), or 4-operator FM through a gritty converter (Mega Drive); never a real room",
    "arcade": "a modern game: punchy, layered and bright, a little synthetic, with a short room at most",
    "ui": "clean app and interface sounds: small, soft and polite, pitched, mostly under half a second, sitting well under a voice",
    "youtube": "commentary-edit punctuation: dry, short and mid-forward so it reads on a phone speaker; often a bell, a drum or "
               "a familiar gag",
    "anime": "anime's sound language: glints, stylised hits and whooshes, bright synthetic sparkle",
    "cartoon": "classic cartoon: pitched, rubbery and comic (slide whistles, boings, bonks)",
    "cinematic": "film and trailer: deep sub, wide, long tails, a big room",
    "sci-fi": "machines, energy and space: hums, beams, servos and synthetic tones",
    "fantasy": "magic and the supernatural: shimmer, bells, swells",
    "horror": "dread: dissonance, scrapes, wrongness",
    "retro-tech": "old media and devices: tape, modems, CRT televisions, early phones and computers",
    "realistic": "meant to pass as the real thing in the scene: one place, one distance, the space it is in and nothing added",
}
# Whether a person has heard it. Only presets heard and kept are in the skill so far.
HEARD = {"kept": "a person listened and kept it"}

SOUNDS = {}    # sound id -> plain title
PRESETS = {}   # preset name -> its entry; the name is unique and starts with its sound id


def sound(sid, title):
    """Name a sound that presets will be takes of. A sound named twice must keep its title."""
    if SOUNDS.setdefault(sid, title) != title:
        raise ValueError(f"sound {sid!r} is already titled {SOUNDS[sid]!r}, not {title!r}")


def preset(sid, take, world, job, *, use, level, heard, loops=False):
    """Register a preset.

    sid    a sound id named with sound(); the function's name must start with it
    take   a few words that tell this preset from the other takes of the same sound ("8-bit fanfare, plain")
    world  one of WORLDS;  job  one of JOBS;  heard  one of HEARD
    use    what a person reaches for it to do, in a few plain words ("Level up, 8-bit; one second, no drums")
    level  how loud its loudest 150 ms is saved, in LUFS: part of the kept sound, never to be changed
    loops  True when the file is a seamless loop
    """
    def wrap(fn):
        name = fn.__name__
        problems = [p for p, bad in (
            (f"a preset named {name!r} already exists", name in PRESETS),
            (f"{name!r} is a recipe's name too", name in sfx_recipes.RECIPES),
            (f"sound {sid!r} has not been named with sound()", sid not in SOUNDS),
            (f"the name must start with its sound id {sid!r}", not name.startswith(sid)),
            (f"world {world!r} is not one of {sorted(WORLDS)}", world not in WORLDS),
            (f"job {job!r} is not one of {sorted(JOBS)}", job not in JOBS),
            (f"heard {heard!r} is not one of {sorted(HEARD)}", heard not in HEARD),
            ("use must say what it is for", not use.strip()),
        ) if bad]
        if problems:
            raise ValueError(f"preset {name}: " + "; ".join(problems))
        PRESETS[name] = {"fn": fn, "sound": sid, "title": SOUNDS[sid], "take": take, "world": world, "job": job, "use": use,
                         "level": float(level), "loops": bool(loops), "heard": heard, "module": fn.__module__}
        return fn
    return wrap


def render_preset(name, seed=1):
    """Render a preset by name: (stereo signal, {mark: seconds}). The first mark is the sync point."""
    if name not in PRESETS:
        raise KeyError(f"no preset named {name!r}; run `sfx.py list`")
    out = PRESETS[name]["fn"](np.random.default_rng(seed))
    x, marks = out if isinstance(out, tuple) else (out, {"start": 0.0})
    x = d.stereo(np.asarray(x, dtype=float))
    for k, v in marks.items():
        if not 0.0 <= v <= len(x) / SR + 1e-9:
            raise ValueError(f"{name}: mark {k!r} at {v} s is outside the sound ({len(x) / SR:.3f} s)")
    return x, {k: round(float(v), 6) for k, v in marks.items()}


def _load():
    for path in sorted((Path(__file__).resolve().parent / "presets").glob("*.py")):
        importlib.import_module(f"presets.{path.stem}")


_load()
