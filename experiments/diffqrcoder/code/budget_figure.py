"""Draw the task 3d histogram: wrong codewords per image, stage 1 vs final.

Run: python code/budget_figure.py --runs b0-srg150 b0-srg150-seeds345 \
         --out results/b0-budget/budget_histogram.png
It pools the budget-b0 rows of the given runs, window reader only.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Reference palette, light mode: categorical slots 1 and 2, validated together.
SERIES = {"stage1": ("Stage 1 (ControlNet only)", "#257de0"),
          "final": ("Final (after SRPG guidance)", "#f47230")}
INK, INK_2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
SPLIT_NAMES = {
    "dev": "Single objects (dev)",
    "confirmation": "Scenes (confirmation)",
    "objects": "Single objects",
    "scenes": "Scenes",
}
W, PANEL_H, PAD = 1100, 300, 70


def font(size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size)


def counts(rows: list[dict], stage: str, t: int) -> np.ndarray:
    """Images per wrong-codeword count 0..t, with one last bin for more than t."""
    totals = np.array([min(r["total"], t + 1) for r in rows if r["stage"] == stage])
    return np.bincount(totals, minlength=t + 2)


def draw(rows_by_split: dict[str, list[dict]], t: int, title: str) -> Image.Image:
    height = 130 + len(rows_by_split) * (PANEL_H + 110)
    image = Image.new("RGB", (W, height), "white")
    pen = ImageDraw.Draw(image)
    pen.text((PAD, 18), title, fill=INK, font=font(20))
    # Legend: one swatch and name per series, so identity is not color alone.
    x = PAD
    for name, color in SERIES.values():
        pen.rounded_rectangle((x, 54, x + 14, 68), 3, fill=color)
        pen.text((x + 22, 52), name, fill=INK_2, font=font(15))
        x += 32 + pen.textlength(name, font=font(15))

    bins = t + 2
    labels = [str(i) for i in range(t + 1)] + [f">{t}"]
    plot_w = W - 2 * PAD
    slot = plot_w / bins
    bar = (slot - 10) / 2
    top = 130
    for split, rows in rows_by_split.items():
        data = {stage: counts(rows, stage, t) for stage in SERIES}
        n = len(rows) // len(SERIES)
        ymax = max(int(max(d.max() for d in data.values())), 1)
        step = max(1, int(np.ceil(ymax / 5)))
        ymax = step * int(np.ceil(ymax / step))
        base = top + PANEL_H
        heading = f"{SPLIT_NAMES.get(split, split)}, n = {n} images"
        pen.text((PAD, top - 30), heading, fill=INK, font=font(16))
        for v in range(0, ymax + 1, step):
            y = base - v / ymax * PANEL_H
            pen.line((PAD, y, W - PAD, y), fill=GRID if v else AXIS, width=1)
            pen.text((PAD - 10, y), str(v), fill=INK_2, font=font(13), anchor="rm")
        for i in range(bins):
            x0 = PAD + i * slot + 5
            for k, (stage, (_, color)) in enumerate(SERIES.items()):
                value = data[stage][i]
                if value == 0:
                    continue
                left = x0 + k * (bar + 2)  # 2 px surface gap between the pair
                y = base - value / ymax * PANEL_H
                # Rounded data end at the top, square end on the baseline.
                pen.rounded_rectangle((left, y, left + bar, base), 4, fill=color)
                pen.rectangle((left, max(y, base - 4), left + bar, base), fill=color)
            pen.text((PAD + (i + 0.5) * slot, base + 8), labels[i], fill=INK_2,
                     font=font(13), anchor="mt")
        # The RS limit sits between the last correctable count and the overflow bin.
        x_t = PAD + (bins - 1) * slot
        for y in range(top - 10, base, 8):
            pen.line((x_t, y, x_t, y + 4), fill=INK, width=2)
        pen.text((x_t - 6, top - 10), f"t = {t}: RS limit",
                 fill=INK, font=font(13), anchor="rt")
        pen.text((PAD + plot_w / 2, base + 30),
                 "wrong codewords per image (window reader)",
                 fill=INK_2, font=font(13), anchor="mt")
        top = base + 110
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--splits", nargs="+", default=["dev", "confirmation"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--title", default="DiffQRCoder baseline: RS-budget use per image (V3-M)"
    )
    args = parser.parse_args()

    rows_by_split = {}
    t = None
    for split in args.splits:
        rows = []
        for run in args.runs:
            path = Path("results") / run / f"{split}.budget.jsonl"
            rows += [r for r in map(json.loads, path.read_text().splitlines())
                     if r["reader"] == "window"]
            t = json.loads(path.with_suffix(".json").read_text())["t"][0]
        rows_by_split[split] = rows
    assert t is not None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    draw(rows_by_split, t, args.title).save(args.out)
    print(args.out)


if __name__ == "__main__":
    main()
