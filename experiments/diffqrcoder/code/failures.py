"""B0.5: locate the wrong modules of each example and compare failed with read ones.

The script needs no GPU. It reads the module maps that `evaluate.py` saved, so it
counts module errors only. Codeword and RS-budget counts belong to tasks 1d and 3c.

Outputs:
    results/<run>/<split>.failures.json  per-example region counts, decoder
                                         agreement, and group means
    results/<run>/<split>.failures.jpg   every final image that a decoder fails,
                                         with its wrong modules outlined
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from evaluate import GRID, READ_THRESHOLD

# Regions of a version-3 code, in the order that assigns overlapping modules
REGIONS = ("finder", "format", "timing", "alignment", "data")
# Outline colors for the wrong modules in the review image
COLORS = {
    "finder": "red",
    "format": "orange",
    "timing": "yellow",
    "alignment": "magenta",
    "data": "cyan",
}
TILE = 368


def region_map(grid: int = GRID) -> np.ndarray:
    """Label each module of a version-3 code with the index of its region.

    The function regions match `evaluate.function_mask`, split by kind.
    """
    labels = np.full((grid, grid), REGIONS.index("data"), dtype=np.int8)
    far = grid - 8
    alignment = np.zeros((grid, grid), dtype=bool)
    alignment[20:25, 20:25] = True
    timing = np.zeros((grid, grid), dtype=bool)
    timing[6, :] = timing[:, 6] = True
    fmt = np.zeros((grid, grid), dtype=bool)
    fmt[8, :9] = fmt[:9, 8] = fmt[8, far:] = fmt[far:, 8] = True
    finder = np.zeros((grid, grid), dtype=bool)
    finder[:8, :8] = finder[:8, far:] = finder[far:, :8] = True
    # Later assignments win. Timing wins over format, because the format strips
    # skip modules (6, 8) and (8, 6), which belong to the timing patterns.
    for name, mask in (
        ("alignment", alignment),
        ("format", fmt),
        ("timing", timing),
        ("finder", finder),
    ):
        labels[mask] = REGIONS.index(name)
    return labels


def wrong_by_region(
    means: np.ndarray, target: np.ndarray, labels: np.ndarray
) -> dict[str, int]:
    """Count the wrong modules in each region of one image."""
    wrong = (means.astype(np.float32) > READ_THRESHOLD) != target.astype(bool)
    return {
        name: int(wrong[labels == index].sum()) for index, name in enumerate(REGIONS)
    }


def outline_errors(
    image: Image.Image,
    means: np.ndarray,
    target: np.ndarray,
    labels: np.ndarray,
    config: dict[str, Any],
) -> Image.Image:
    """Draw a colored box around each wrong module, by region."""
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    wrong = (means.astype(np.float32) > READ_THRESHOLD) != target.astype(bool)
    size, pad = config["module_size"], config["padding"]
    for row, col in zip(*np.nonzero(wrong), strict=True):
        left, top = pad + col * size, pad + row * size
        color = COLORS[REGIONS[labels[row, col]]]
        box = (left, top, left + size - 1, top + size - 1)
        draw.rectangle(box, outline=color, width=3)
    return canvas


def group_means(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    """Average the final-image region counts for read and failed examples."""
    out: dict[str, Any] = {}
    for group, ok in (("read", 1.0), ("failed", 0.0)):
        chosen = [row for row in rows if row[key] == ok]
        out[group] = {"n": len(chosen)}
        for name in REGIONS:
            values = [row["final_wrong"][name] for row in chosen]
            out[group][name] = round(float(np.mean(values)), 2) if values else None
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    labels = region_map()
    sizes = {name: int((labels == i).sum()) for i, name in enumerate(REGIONS)}

    for split in config["splits"]:
        image_dir = args.output_dir / split
        scores = args.results_dir / f"{split}.scores.jsonl"
        rows = []
        failed_tiles = []
        for line in scores.read_text().splitlines():
            score = json.loads(line)
            maps = np.load(image_dir / f"{score['id']}_modules.npz")
            row = {
                "id": score["id"],
                "zxing": score["final_ssr_zxing"],
                "wechat": score["final_ssr_wechat"],
                "stage1_wrong": wrong_by_region(maps["stage1"], maps["target"], labels),
                "final_wrong": wrong_by_region(maps["final"], maps["target"], labels),
            }
            rows.append(row)
            if row["zxing"] == 0.0 or row["wechat"] == 0.0:
                image = Image.open(image_dir / f"{score['id']}_final.png")
                tile = outline_errors(
                    image, maps["final"], maps["target"], labels, config
                )
                failed_tiles.append((row, tile))

        agreement = {
            f"zxing {int(z)} / wechat {int(w)}": sum(
                1 for row in rows if (row["zxing"], row["wechat"]) == (z, w)
            )
            for z in (1.0, 0.0)
            for w in (1.0, 0.0)
        }
        summary = {
            "run": config["run"],
            "set": split,
            "n": len(rows),
            "region_sizes": sizes,
            "decoder_agreement": agreement,
            "final_wrong_by_zxing": group_means(rows, "zxing"),
            "final_wrong_by_wechat": group_means(rows, "wechat"),
            "examples": rows,
        }
        out_json = args.results_dir / f"{split}.failures.json"
        out_json.write_text(json.dumps(summary, indent=2) + "\n")

        if failed_tiles:
            sheet = Image.new("RGB", (TILE * len(failed_tiles), TILE + 22), "white")
            draw = ImageDraw.Draw(sheet)
            for index, (row, tile) in enumerate(failed_tiles):
                text = f"{row['id']} Z{row['zxing']:.0f} W{row['wechat']:.0f}"
                draw.text((index * TILE + 4, 4), text, fill="black")
                sheet.paste(tile.resize((TILE, TILE)), (index * TILE, 22))
            sheet.save(args.results_dir / f"{split}.failures.jpg", quality=90)

        print(f"failures: {config['run']} {split}: {agreement}")
        print("  final wrong modules by WeChat result:")
        print(f"  {json.dumps(summary['final_wrong_by_wechat'])}")
        print("  final wrong modules by ZXing result:")
        print(f"  {json.dumps(summary['final_wrong_by_zxing'])}")


if __name__ == "__main__":
    main()
