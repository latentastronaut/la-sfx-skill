#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "scipy"]
# ///
"""Rewrite the generated part of skills/sfx/references/worlds.md: which presets exist for each world and job.

  uv run tools/worlds_md.py            rewrite it from the preset registry
  uv run tools/worlds_md.py --check    exit 1 if it is out of date (the tests do the same check)

Only the text between the two markers is written; the prose around it is edited by hand.
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "skills" / "sfx" / "scripts"))
sys.dont_write_bytecode = True
import sfx_presets  # noqa: E402

PAGE = REPO / "skills" / "sfx" / "references" / "worlds.md"
BEGIN = "<!-- presets: written by tools/worlds_md.py from the preset registry; do not edit by hand -->"
END = "<!-- end of presets -->"


def section():
    """The generated text: a count per world and job, then every preset's name under its world and job."""
    P, jobs = sfx_presets.PRESETS, list(sfx_presets.JOBS)
    worlds = [w for w in sfx_presets.WORLDS if any(s["world"] == w for s in P.values())]
    empty = [w for w in sfx_presets.WORLDS if w not in worlds]
    out = [f"{len(P)} presets, every one heard and kept by a person. `sfx.py list <name>` describes one; "
           "`sfx.py list --world <world> --job <job>` lists them with what each is for.", "",
           "| World | " + " | ".join(jobs) + " | All |", "|---" * (len(jobs) + 2) + "|"]
    for w in worlds:
        n = [sum(1 for s in P.values() if s["world"] == w and s["job"] == j) for j in jobs]
        out.append(f"| {w} | " + " | ".join(str(k) if k else "" for k in n) + f" | {sum(n)} |")
    for w in worlds:
        out += ["", f"### {w}", ""]
        for j in jobs:
            names = [k for k, s in P.items() if s["world"] == w and s["job"] == j]
            if names:
                out.append(f"- **{j}**: " + ", ".join(f"`{k}`" for k in names))
    if empty:
        out += ["", "No presets yet: " + ", ".join(empty) + ". Build in those worlds from the descriptions above, and say the sound "
                "has not been heard."]
    return "\n".join(out)


def rewrite(text):
    if text.count(BEGIN) != 1 or text.count(END) != 1 or text.index(BEGIN) > text.index(END):
        sys.exit(f"{PAGE} must hold the two markers once each, in order:\n{BEGIN}\n{END}")
    head, rest = text.split(BEGIN)
    return head + BEGIN + "\n" + section() + "\n" + END + rest.split(END, 1)[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only say whether the page is up to date")
    a = ap.parse_args()
    text = PAGE.read_text()
    new = rewrite(text)
    if a.check:
        print("up to date" if new == text else f"{PAGE.name} is out of date: run uv run tools/worlds_md.py")
        sys.exit(0 if new == text else 1)
    if new != text:
        PAGE.write_text(new)
    print(f"{PAGE}: {len(sfx_presets.PRESETS)} presets" + ("" if new != text else " (already up to date)"))


if __name__ == "__main__":
    main()
