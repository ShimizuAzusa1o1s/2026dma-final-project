"""Score the B0 images: decoding, module errors, and CLIP metrics.

For each example, the script scores the stage-1 image and the final image, and
writes these files:
    results/<run>/<split>.scores.jsonl           all per-example fields; "score" is
                                                 the final SSR with ZXing
    results/<run>/<split>.<metric>.scores.jsonl  "score" is the final value of one
                                                 metric: ssr_wechat or clip_aes
    results/<run>/<split>.metrics.json           means over the split
    <output_dir>/<split>/<id>_modules.npz        module means for task 3c
"""

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import open_clip
import torch
import zxingcpp
from PIL import Image
from torch import nn

# Version 3 QR code: 29 x 29 modules
GRID = 29
# Provisional center region M0 (decision D13): rows and columns 10-18
M0 = slice(10, 19)
# A module reads as light when its center mean is above this gray level
READ_THRESHOLD = 0.5


def function_mask(grid: int = GRID) -> np.ndarray:
    """Mark the version-3 function modules, which RS does not protect.

    Covers the finder patterns with separators, the timing patterns, the format
    information with the dark module, and the one alignment pattern.
    """
    mask = np.zeros((grid, grid), dtype=bool)
    far = grid - 8
    # Finder patterns and their separators
    mask[:8, :8] = mask[:8, far:] = mask[far:, :8] = True
    # Format information around the finders, which includes the dark module
    mask[8, :9] = mask[:9, 8] = mask[8, far:] = mask[far:, 8] = True
    # Timing patterns
    mask[6, :] = mask[:, 6] = True
    # Alignment pattern centered on module (22, 22)
    mask[20:25, 20:25] = True
    return mask


def to_gray(image: Image.Image) -> np.ndarray:
    """Convert an image to gray levels in [0, 1] with the repo's weights."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def module_means(image: Image.Image, padding: int, module_size: int) -> np.ndarray:
    """Average the central window of each module, as the repo's SRL reads it.

    The window matches `RegionMeanFilter` in
    `diffqrcoder/losses/scanning_robust_loss.py:62-63`: it starts at
    center - radius and ends before center + radius, with radius = ceil(s / 6).
    """
    gray = to_gray(image)[padding:-padding, padding:-padding]
    size = GRID * module_size
    modules = gray[:size, :size].reshape(GRID, module_size, GRID, module_size)
    center = module_size // 2
    radius = -(-module_size // 6)
    window = slice(center - radius, center + radius)
    return modules[:, window, :, window].mean(axis=(1, 3))


def target_bits(qrcode: Image.Image, module_size: int) -> np.ndarray:
    """Read the target bits from the clean code, with 1 for a light module.

    The clean code has a quiet zone of 4 modules, so its padding is 4 * s.
    """
    gray = to_gray(qrcode)
    padding = 4 * module_size
    center = padding + np.arange(GRID) * module_size + module_size // 2
    return (gray[np.ix_(center, center)] > READ_THRESHOLD).astype(np.uint8)


class Decoders:
    """Decode with ZXing and the OpenCV WeChat decoder (decision D7)."""

    def __init__(self, wechat_dir: Path) -> None:
        self.wechat = cv2.wechat_qrcode_WeChatQRCode(
            str(wechat_dir / "detect.prototxt"),
            str(wechat_dir / "detect.caffemodel"),
            str(wechat_dir / "sr.prototxt"),
            str(wechat_dir / "sr.caffemodel"),
        )

    def zxing(self, image: Image.Image) -> list[str]:
        return [r.text for r in zxingcpp.read_barcodes(np.asarray(image))]

    def wechat_texts(self, image: Image.Image) -> list[str]:
        bgr = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
        texts, _ = self.wechat.detectAndDecode(bgr)
        return list(texts)


class AestheticHead(nn.Module):
    """The LAION improved-aesthetic-predictor MLP on CLIP ViT-L/14 embeddings.

    The layer indices match the released state dict, so its keys load directly.
    """

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(768, 1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class ClipScorer:
    """Compute CLIP-aes and CLIP scores with CLIP ViT-L/14 (OpenAI weights)."""

    def __init__(self, head_path: Path, device: str) -> None:
        self.device = device
        # The OpenAI weights were trained with QuickGELU, so the plain ViT-L-14
        # config would give wrong embeddings
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-L-14-quickgelu", pretrained="openai", device=device
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer("ViT-L-14-quickgelu")
        self.head = AestheticHead().to(device).eval()
        self.head.load_state_dict(torch.load(head_path, map_location=device))

    @torch.no_grad()
    def image_embedding(self, image: Image.Image) -> torch.Tensor:
        pixels = self.preprocess(image).unsqueeze(0).to(self.device)
        embedding = self.model.encode_image(pixels).float()
        return embedding / embedding.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def text_embedding(self, text: str) -> torch.Tensor:
        tokens = self.tokenizer([text]).to(self.device)
        embedding = self.model.encode_text(tokens).float()
        return embedding / embedding.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def aesthetic(self, embedding: torch.Tensor) -> float:
        # The head was trained on L2-normalized embeddings
        return float(self.head(embedding).item())


def git_commit() -> str:
    """Return the short hash of HEAD, with "-dirty" if the tree has changes.

    The suffix shows that the results came from uncommitted code.
    """
    result = subprocess.run(
        ["git", "describe", "--always", "--dirty", "--abbrev=7"],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def score_image(
    image: Image.Image,
    expected: str,
    target: np.ndarray,
    data: np.ndarray,
    prompt_embedding: torch.Tensor,
    decoders: Decoders,
    clip: ClipScorer,
    config: dict[str, Any],
) -> tuple[dict[str, Any], np.ndarray]:
    """Score one image.

    Returns:
        The metric record and the 29 x 29 module means.
    """
    means = module_means(image, config["padding"], config["module_size"])
    wrong = (means > READ_THRESHOLD).astype(np.uint8) != target
    module = config["module_size"]
    low = config["padding"] + M0.start * module
    high = config["padding"] + M0.stop * module
    crop = image.crop((low, low, high, high))

    embedding = clip.image_embedding(image)
    record = {
        "ssr_zxing": float(expected in decoders.zxing(image)),
        "ssr_wechat": float(expected in decoders.wechat_texts(image)),
        "module_err_data": float(wrong[data].mean()),
        "module_err_m0": float(wrong[M0, M0][data[M0, M0]].mean()),
        "clip_aes": clip.aesthetic(embedding),
        "clip_score": float((embedding @ prompt_embedding.T).item()),
        "clip_m0": float((clip.image_embedding(crop) @ prompt_embedding.T).item()),
    }
    return record, means


def forced_back(
    stage1_means: np.ndarray,
    final_means: np.ndarray,
    target: np.ndarray,
    data: np.ndarray,
) -> float | None:
    """Return the share of wrong M0 modules in stage 1 that are right at the end.

    The value is None when no M0 data module is wrong in stage 1.
    """
    region = data[M0, M0]
    wrong1 = ((stage1_means > READ_THRESHOLD) != target)[M0, M0][region]
    wrong2 = ((final_means > READ_THRESHOLD) != target)[M0, M0][region]
    if not wrong1.any():
        return None
    return float((wrong1 & ~wrong2).sum() / wrong1.sum())


def mean_of(rows: list[dict[str, Any]], key: str) -> float | None:
    """Average one field over the rows, and skip missing values."""
    values = [row[key] for row in rows if row[key] is not None]
    return round(float(np.mean(values)), 4) if values else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", required=True, help="one of the config's splits")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    if args.split not in config["splits"]:
        parser.error(f"--split {args.split!r} is not in {config['splits']}")
    prompts = json.loads(Path(config["prompts"]).read_text())[args.split]
    image_dir = args.output_dir / args.split
    args.results_dir.mkdir(parents=True, exist_ok=True)

    decoders = Decoders(args.models_dir / "wechat")
    clip = ClipScorer(args.models_dir / "aesthetic-l14-linearMSE.pth", args.device)
    qrcode = Image.open(config["qrcode"])
    target = target_bits(qrcode, config["module_size"])
    data = ~function_mask()

    # The clean code fixes the expected message, so a wrong decode scores 0
    found = zxingcpp.read_barcodes(np.asarray(qrcode.convert("RGB")))
    if not found:
        raise SystemExit(f"ZXing cannot read the target code {config['qrcode']}")
    expected = found[0].text
    print(f"target: {expected!r}, ECC level {getattr(found[0], 'ec_level', '?')}")

    manifest = image_dir / "manifest.jsonl"
    rows = []
    for line in manifest.read_text().splitlines():
        example = json.loads(line)
        prompt_embedding = clip.text_embedding(prompts[example["prompt_id"]])
        row: dict[str, Any] = dict(example)
        means = {}
        for stage in ("stage1", "final"):
            image = Image.open(image_dir / f"{example['id']}_{stage}.png")
            record, means[stage] = score_image(
                image, expected, target, data, prompt_embedding, decoders, clip, config
            )
            row.update({f"{stage}_{key}": value for key, value in record.items()})
        row["forced_back_m0"] = forced_back(
            means["stage1"], means["final"], target, data
        )
        row["score"] = row["final_ssr_zxing"]
        np.savez_compressed(
            image_dir / f"{example['id']}_modules.npz",
            stage1=means["stage1"].astype(np.float16),
            final=means["final"].astype(np.float16),
            target=target,
            data_mask=data,
        )
        rows.append(row)
        print(json.dumps(row), flush=True)

    prefix = args.results_dir / args.split
    with open(f"{prefix}.scores.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    # One file per compared metric, in the {"id", "score"} form of the bootstrap
    for metric in ("ssr_wechat", "clip_aes"):
        with open(f"{prefix}.{metric}.scores.jsonl", "w") as f:
            for row in rows:
                record = {"id": row["id"], "score": row[f"final_{metric}"]}
                f.write(json.dumps(record) + "\n")

    keys = [key for key in rows[0] if key not in ("id", "prompt_id", "seed")]
    metrics = {
        "run": config["run"],
        "set": args.split,
        "config": str(args.config),
        "seeds": config["seeds"],
        "commit": git_commit(),
        "n": len(rows),
        "target": expected,
        "metrics": {key: mean_of(rows, key) for key in keys if key != "score"},
    }
    Path(f"{prefix}.metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics["metrics"], indent=2))


if __name__ == "__main__":
    main()
