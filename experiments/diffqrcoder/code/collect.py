"""Copy a run's images into the repository and draw one review grid per split.

Outputs:
    results/<run>/images/<split>/<id>_{stage1,final}.png  copies of the images
    results/<run>/<split>.grid.jpg                        one row per example:
                                                          stage 1 | final, labeled
"""

import argparse
import json
import shutil
from pathlib import Path

from PIL import Image, ImageDraw

# Each image is shrunk to this width in the grid, so a 6-row grid stays small
TILE = 368
LABEL_HEIGHT = 22


def label(row: dict) -> str:
    """Summarize one example's scores for both stages in one line."""
    parts = [row["id"]]
    for stage in ("stage1", "final"):
        parts.append(
            f"{stage}: SSR {row[f'{stage}_ssr_zxing']:.0f}/"
            f"{row[f'{stage}_ssr_wechat']:.0f}, "
            f"err {row[f'{stage}_module_err_data']:.1%}, "
            f"aes {row[f'{stage}_clip_aes']:.2f}"
        )
    return " | ".join(parts)


def draw_grid(rows: list[dict], image_dir: Path, path: Path) -> None:
    """Draw stage 1 and the final image side by side, one example per row."""
    height = TILE + LABEL_HEIGHT
    grid = Image.new("RGB", (2 * TILE, height * len(rows)), "white")
    draw = ImageDraw.Draw(grid)
    for index, row in enumerate(rows):
        top = index * height
        draw.text((4, top + 4), label(row), fill="black")
        for column, stage in enumerate(("stage1", "final")):
            image = Image.open(image_dir / f"{row['id']}_{stage}.png").convert("RGB")
            tile = image.resize((TILE, TILE), Image.LANCZOS)
            grid.paste(tile, (column * TILE, top + LABEL_HEIGHT))
    grid.save(path, quality=90)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    for split in config["splits"]:
        source = args.output_dir / split
        target = args.results_dir / "images" / split
        target.mkdir(parents=True, exist_ok=True)
        for png in sorted(source.glob("*.png")):
            shutil.copy2(png, target / png.name)

        scores = args.results_dir / f"{split}.scores.jsonl"
        rows = [json.loads(line) for line in scores.read_text().splitlines()]
        grid_path = args.results_dir / f"{split}.grid.jpg"
        draw_grid(rows, target, grid_path)
        print(f"collect: {len(rows)} examples -> {target}, {grid_path}")


if __name__ == "__main__":
    main()
