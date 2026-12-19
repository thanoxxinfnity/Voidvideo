#!/usr/bin/env python3
"""
Expand @character mentions into full visual descriptions (the "character card" jugaad).

Big closed models know named characters because their training data links names to looks, and many products also
rewrite the prompt before it reaches the model. Our Wan LoRA only knows words, so we do the rewriting ourselves:

    python scripts/expand_prompt.py "@ren faces @kuro in a ruined street, ren raises two fingers, kuro lunges"

-> "Medium shot, static camera. On the left, a young man with messy brown hair and a red headband ... On the right, a broad-shouldered
    man with a shaved head and a scar ... Left: ren raises two fingers. Right: kuro lunges. Traditional 2D hand-drawn anime."
Names are matched case-insensitively; the first mentioned card goes left, the second right (third = center background).
Cards live in configs/characters.json (add your own, or pass --cards).
"""
import argparse
import json
import re
import sys
from pathlib import Path

DEFAULT_CARDS = Path(__file__).resolve().parent.parent / "configs" / "characters.json"
VFX_CARDS = Path(__file__).resolve().parent.parent / "configs" / "vfx_cards.json"
POSITIONS = {1: ["in the center"], 2: ["on the left", "on the right"], 3: ["on the left", "on the right", "in the center background"]}
STYLE = "Traditional 2D hand-drawn anime."


def expand(prompt: str, cards: dict, camera: str = "Medium shot, static camera.", vfx: dict = None) -> str:
    """@name -> character card, #name -> effect card (see configs/vfx_cards.json)."""
    vfx = vfx or {}
    effects = []
    for m in re.finditer(r"#(\w+)", prompt):
        k = m.group(1).lower()
        if k not in vfx:
            raise KeyError(f"unknown effect #{k}; known: {', '.join(x for x in vfx if not x.startswith('_'))}")
        effects.append(vfx[k])
    prompt = re.sub(r"#(\w+)", lambda m: m.group(1).replace("_", " "), prompt)
    out = _expand_chars(prompt, cards, camera)
    if effects:
        out = out.replace(f" {STYLE}", "") + " Effects: " + "; ".join(effects) + ". " + STYLE
    return out


def _expand_chars(prompt: str, cards: dict, camera: str) -> str:
    names = [m.group(1).lower() for m in re.finditer(r"@(\w+)", prompt)]
    seen = []
    for n in names:
        if n not in cards:
            raise KeyError(f"unknown character @{n}; known: {', '.join(k for k in cards if not k.startswith('_'))}")
        if n not in seen:
            seen.append(n)
    if not seen:
        return prompt if prompt.rstrip().endswith(".") else prompt.rstrip() + "."
    if len(seen) > 3:
        print("warning: 4+ characters in one shot mix up; compose them in layers instead", file=sys.stderr)
    pos = POSITIONS.get(len(seen), POSITIONS[3] + ["in the background"] * (len(seen) - 3))
    intro = " ".join(f"{p.capitalize()}, {cards[n]['look']}." + (f" {cards[n]['body'].capitalize()}." if cards[n].get("body") else "")
                     for n, p in zip(seen, pos))
    where = dict(zip(seen, pos))
    # Keep the user's action text, but tie every @name to its position so the model does not swap the roles.
    action = re.sub(r"@(\w+)", lambda m: f"the character {where[m.group(1).lower()]}" if len(seen) > 1 else "the character", prompt)
    action = re.sub(r"(^|[.!?] )([a-z])", lambda m: m.group(1) + m.group(2).upper(), action)
    return f"{camera} {intro} {action.rstrip('.')}. {STYLE}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--cards", default=str(DEFAULT_CARDS))
    ap.add_argument("--camera", default="Medium shot, static camera.")
    args = ap.parse_args()
    cards = {k.lower(): v for k, v in json.load(open(args.cards)).items()}
    vfx = {k.lower(): v for k, v in json.load(open(VFX_CARDS)).items()}
    print(expand(args.prompt, cards, args.camera, vfx))


if __name__ == "__main__":
    main()
