"""A small MiniWoB-sized screen drawn with PIL, for smoke tests without the env."""

from __future__ import annotations

import textwrap

from PIL import Image, ImageDraw

from ddcu.types import Candidate, Observation

WIDTH, HEIGHT = 160, 210


def synthetic_observation(task: str = "Click the Submit button.", text_options: list[str] | None = None) -> Observation:
    image = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, WIDTH, 50), fill=(255, 255, 200))
    draw.multiline_text((4, 4), "\n".join(textwrap.wrap(task, 25)), fill="black")

    elements = [
        ("input_text", "", (10, 65, 150, 85)),
        ("button", "Cancel", (10, 100, 70, 125)),
        ("button", "Submit", (85, 100, 150, 125)),
        ("button", "Help", (10, 140, 70, 165)),
    ]
    candidates = []
    for i, (role, text, box) in enumerate(elements):
        if role == "button":
            draw.rectangle(box, fill=(220, 220, 220), outline="black")
        else:
            draw.rectangle(box, fill="white", outline="gray")
        draw.text((box[0] + 5, box[1] + 6), text, fill="black")
        candidates.append(Candidate(index=i, ref=100 + i, role=role, text=text, bbox=box, editable=role == "input_text"))

    return Observation(task=task, screenshot=image, candidates=candidates, text_options=text_options or [])
