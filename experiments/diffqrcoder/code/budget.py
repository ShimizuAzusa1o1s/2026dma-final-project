"""Step 0 of task 3d: how much of the RS budget DiffQRCoder images use.

For each image of a run, at stage 1 and after stage 2, count the wrong
codewords with tools/qr-measure (both readers) and join the decoder results
that eval-b0 saved. Needs no GPU.

Writes results/<run>/<split>.budget.jsonl (one row per image, stage, and
reader) and results/<run>/<split>.budget.json (summaries).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools" / "qr-measure"))
from qr_measure import (  # noqa: E402
    READERS,
    Geometry,
    codeword_errors,
    codeword_map,
    read_format,
    read_modules,
    region_errors,
)

STAGES = ("stage1", "final")


def target_geometry(qrcode: Image.Image, module_size: int) -> Geometry:
    """Version from the clean code's width, with its 4-module quiet zone."""
    n = qrcode.width // module_size - 8
    return Geometry((n - 17) // 4, module_size, 4 * module_size)


def summarize(rows: list[dict]) -> dict:
    """Budget statistics per stage and reader, and decoding within the budget."""
    summary = {}
    for stage in STAGES:
        for reader in READERS:
            sel = [r for r in rows if r["stage"] == stage and r["reader"] == reader]
            total = np.array([r["total"] for r in sel])
            usage = np.array([r["max_usage"] for r in sel])
            within = usage <= 1
            entry = {
                "n": len(sel),
                "wrong_codewords_mean": float(total.mean()),
                "wrong_codewords_median": float(np.median(total)),
                "wrong_codewords_max": int(total.max()),
                "usage_mean": float(usage.mean()),
                "usage_p90": float(np.quantile(usage, 0.9)),
                "within_budget": int(within.sum()),
                "over_half_budget": int((usage > 0.5).sum()),
            }
            for decoder in ("zxing", "wechat"):
                ok = np.array([r[f"decoded_{decoder}"] for r in sel], dtype=bool)
                entry[f"{decoder}_fail_within_budget"] = int((within & ~ok).sum())
                entry[f"{decoder}_read_over_budget"] = int((~within & ok).sum())
            summary[f"{stage}/{reader}"] = entry
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    qrcode = Image.open(config["qrcode"])
    target_geom = target_geometry(qrcode, config["module_size"])
    target = read_modules(qrcode, target_geom, "center_otsu")
    ecc, _ = read_format(target)
    cmap = codeword_map(target_geom.version, ecc)
    geom = Geometry(target_geom.version, config["module_size"], config["padding"])

    for split in config["splits"]:
        rows = []
        scores = args.results_dir / f"{split}.scores.jsonl"
        for line in scores.read_text().splitlines():
            score = json.loads(line)
            for stage in STAGES:
                name = f"{score['id']}_{stage}.png"
                image = Image.open(args.output_dir / split / name)
                for reader in READERS:
                    read = read_modules(image, geom, reader)
                    blocks = codeword_errors(read, target, cmap)
                    rows.append({
                        "id": score["id"],
                        "stage": stage,
                        "reader": reader,
                        "data": sum(b.data for b in blocks),
                        "ecc": sum(b.ecc for b in blocks),
                        "total": sum(b.total for b in blocks),
                        "max_usage": max(b.usage for b in blocks),
                        "regions": region_errors(read, target, geom.version),
                        "decoded_zxing": score[f"{stage}_ssr_zxing"] == 1.0,
                        "decoded_wechat": score[f"{stage}_ssr_wechat"] == 1.0,
                    })
        out = args.results_dir / f"{split}.budget.jsonl"
        out.write_text("".join(json.dumps(r) + "\n" for r in rows))
        summary = {"version": geom.version, "ecc": ecc, "t": cmap.t, **summarize(rows)}
        summary_path = args.results_dir / f"{split}.budget.json"
        summary_path.write_text(json.dumps(summary, indent=2))
        final = summary["final/window"]
        print(f"budget: {config['run']} {split}: final window reader, "
              f"{final['wrong_codewords_mean']:.2f} wrong codewords on average "
              f"(max {final['wrong_codewords_max']}, t = {cmap.t}), "
              f"{final['within_budget']}/{final['n']} within budget")


if __name__ == "__main__":
    main()
