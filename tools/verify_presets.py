#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "scipy"]
# ///
"""Check that every preset still makes the exact samples a person heard and kept. A maintainer tool, not a CI test: it
reads the listening lab's renders and verdicts in lab/out/, which are not in the repository.

  uv run tools/verify_presets.py                  every preset, and how many kept sounds each lab group has promoted
  uv run tools/verify_presets.py --group game2    one lab group (repeatable); a kept sound left out is then a failure

For each preset: render it at seed 1, save-level it exactly as `sfx.py make` does, and hash the 24-bit samples the way
the lab hashed the file the listener kept (sha256 of the rounded int24 samples, first 16 hex digits). The hash, the
marks, the level and the loop flag must all match the lab's manifest. A mismatch is a bug in the preset. A preset is
checked against the kept take of the same name, or the one `LAB_NAME` names for a preset renamed on its way in.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # one core, lowest priority: it renders every preset
    os.environ.setdefault(_v, "1")
os.nice(19)

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "skills" / "sfx" / "scripts"))
sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

import sfx_dsp as d  # noqa: E402
import sfx_presets  # noqa: E402

LAB = REPO / "lab" / "out"
WORLD = {"real": "realistic"}          # the lab's style names that changed on the way into the skill

# Presets whose public name is not the name of the lab take that was kept: preset name -> lab take name. Every other
# preset has its lab take's name.
LAB_NAME = {
    "message_swoosh_short_air": "message_swoosh_existing_recipe",
    "ding_text_bright": "ding_text_kit_fit",
    "say_wow_wand_chimes": "say_wow_chime_shimmer_fit",
    "sonar_ping_long_tail": "sonar_ping_horror_return",
    "sonar_ping_closing_in": "sonar_ping_pair_quick",
    "sonar_ping_steady_loop": "sonar_ping_pair_loop",
    "level_up_8bit_fanfare_plain": "level_up_8bit_fanfare_a",
    "level_up_8bit_fanfare_crash": "level_up_8bit_fanfare_b",
    "game_over_8bit_slowing_fall": "game_over_8bit_ritardando_a",
    "game_over_8bit_lament": "game_over_8bit_lament_b",
    "system_chimes_descending": "windows_duhn_chimes_descending",
    "system_chimes_win11_two_note": "windows_duhn_win11_two_note",
    "night_woods_horned_owls": "night_owl_frogs_owl_only",
    "night_woods_tawny_owl": "night_owl_frogs_tawny",
}


def lab_name(preset):
    return LAB_NAME.get(preset, preset)

# The chip presets carry a DC-blocking high-pass that the lab takes did not have (several sat well off zero and thumped
# when cut). Without it every one matched its lab hash; these are the hashes with it.
DC_FIXED = {
    "chip_pickup_s1": "ff62a1dc985e88ad", "chip_pickup_s2": "90d1e0a9a9f9618a", "chip_pickup_s3": "8dbf9aa8790db24d",
    "chip_laser_s1": "98ac492668f591c2", "chip_laser_s2": "83b756b75b48b3fe", "chip_laser_s3": "f6559d45e09e0813",
    "chip_explosion_s1": "921b83d59ebb418e", "chip_explosion_s2": "a4c62e1503f5ee5e", "chip_explosion_s3": "913614ef067f9265",
    "chip_powerup_s1": "59619f93aec8b2c6", "chip_powerup_s2": "a639d46ef6567c09", "chip_powerup_s3": "b41849a94e723850",
    "chip_hit_s1": "291cc54d255d3d17", "chip_hit_s2": "ba46b5b240eb3e0a", "chip_hit_s3": "f67cde922bae7455",
    "chip_jump_s1": "7445947c3859bf9a", "chip_jump_s2": "08021c8a21cdbfab", "chip_jump_s3": "94d57f67b44d9e22",
    "chip_blip_s1": "808b31c955354490", "chip_blip_s2": "485a8a6c97a2d204", "chip_blip_s3": "f648a31e0d863682",
    "chip_wave_triangle": "f21058369d49f80e", "chip_wave_breaker": "c45dbb576c866a9c", "chip_wave_tan": "e4a88291da446b3c",
    "chip_wave_whistle": "07b8ef2390779f0e", "chip_wave_pink": "83b0329baf1e1fb5", "chip_wave_bitnoise": "a3bb9b84d11910ca",
    "chip_wave_buzz": "21423272b4fa0c79", "chip_wave_holo": "a475b483f171fac4", "chip_wave2_voice": "6d285c437891e68f",
    "chip_wave2_fmsyn": "34a4529805486ed8", "chip_wave2_rasp": "7426cc090c03615a",
}

# Presets changed on purpose after they were kept: preset name -> the hash they have now.
CHANGED = {
    "modem_full_handshake": "45684daa0f9e5b30",   # dials 1-212-555-0123, a number set aside for fiction
}


def digest(x):
    """The lab's hash of a levelled sound: sha256 of its samples rounded to 24-bit integers."""
    return hashlib.sha256(np.round(x * 8388607.0).astype("<i4").tobytes()).hexdigest()[:16]


def kept():
    """name -> (lab group, manifest entry) for every take whose verdict is keep for the version in its manifest."""
    verdicts = json.loads((LAB / "verdicts.json").read_text())
    out = {}
    for mpath in sorted(LAB.glob("*/manifest.json")):
        group = mpath.parent.name
        for name, entry in json.loads(mpath.read_text()).items():
            v = verdicts.get(f"{group}/{name}", {})
            if v.get("verdict") == "keep" and v.get("version") == entry["version"]:
                if name in out:
                    sys.exit(f"two lab groups have a kept take named {name}: {out[name][0]} and {group}")
                out[name] = (group, entry)
    return out


def check(name, group, entry):
    """The ways a preset differs from the take that was kept; empty when it is the same sound."""
    spec = sfx_presets.PRESETS[name]
    x, marks = sfx_presets.render_preset(name, seed=1)
    h = digest(d.level(x, spec["level"]))
    want = CHANGED.get(name) or (DC_FIXED[lab_name(name)] if group == "chip" else entry["hash"])
    problems = []
    if h != want:
        problems.append(f"samples differ (hash {h}, kept {want})")
    if marks != entry["marks"]:
        problems.append(f"marks {marks}, kept {entry['marks']}")
    if spec["level"] != entry["level"]:
        problems.append(f"level {spec['level']}, kept {entry['level']}")
    if spec["loops"] != entry["loops"]:
        problems.append(f"loops {spec['loops']}, kept {entry['loops']}")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", action="append", help="only this lab group (repeatable)")
    a = ap.parse_args()
    if not (LAB / "verdicts.json").is_file():
        sys.exit(f"no listening record at {LAB}: this tool needs the lab's renders and verdicts")
    keep = kept()
    groups = sorted({g for g, _ in keep.values()})
    for g in a.group or []:
        if g not in groups:
            sys.exit(f"no lab group {g!r} with kept takes; the groups are {', '.join(groups)}")
    wanted = set(a.group or groups)
    failed = 0
    for table in ("LAB_NAME", "CHANGED"):
        for k in globals()[table]:
            if k not in sfx_presets.PRESETS:
                failed += 1
                print(f"FAIL {table} lists {k}, which is not a preset")
    labs = [lab_name(n) for n in sfx_presets.PRESETS]
    for t in sorted({t for t in labs if labs.count(t) > 1}):
        failed += 1
        print(f"FAIL two presets stand for the lab take {t}")
    for name, spec in sfx_presets.PRESETS.items():
        lab = lab_name(name)
        if lab not in keep:
            failed += 1
            print(f"FAIL {name}: no lab take named {lab} was kept, so it cannot be a preset")
            continue
        group, entry = keep[lab]
        if group not in wanted:
            continue
        problems = check(name, group, entry)
        filed = (WORLD.get(entry["style"], entry["style"]), entry["role"])
        if (spec["world"], spec["job"]) != filed:
            print(f"note {name}: filed as {spec['world']} {spec['job']}; the lab had {filed[0]} {filed[1]}")
        if problems:
            failed += 1
            print(f"FAIL {name}: " + "; ".join(problems))
    print()
    for g in sorted(wanted):
        names = [n for n, (gg, _) in keep.items() if gg == g]
        missing = [n for n in names if n not in labs]
        print(f"{g:<8} {len(names) - len(missing):>3} of {len(names)} kept takes are presets")
        if missing and a.group:
            failed += len(missing)
            for n in missing:
                print(f"  FAIL not promoted: {n}")
    checked = sum(1 for t in labs if t in keep and keep[t][0] in wanted)
    print(f"\n{checked} presets checked, {failed} failure(s)" + ("" if failed else ": every preset is the sound that was kept"))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
