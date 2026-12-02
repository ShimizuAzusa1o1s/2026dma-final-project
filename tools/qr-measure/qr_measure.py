"""Measure a generated QR image against its target code (task 3c).

Three measurements: the module grid read from the image, codeword errors and
RS-budget usage per block, and decode success with ZXing and WeChat.
Conventions: module matrices are indexed [row, col], and 1 means dark.

Run: python qr_measure.py IMAGE --qrcode TARGET.png --module-size 20 --padding 78
"""

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import zxingcpp
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qr-codeword-map"))
from qr_codeword_map import (  # noqa: E402
    CodewordMap,
    codeword_map,
    function_regions,
    read_format,
)

# Only "window" passed the decoder check on B0 images (see README.md).
READERS = ("window", "center_otsu")


@dataclass
class Geometry:
    """Where the module grid sits in an axis-aligned image."""

    version: int
    module_size: int  # pixels per module
    padding: int  # pixels from the image edge to the first module

    @property
    def n(self) -> int:
        return 17 + 4 * self.version


def to_gray(image: Image.Image) -> np.ndarray:
    """Gray levels in [0, 1] with the ITU-R 601 weights that DiffQRCoder uses."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def window_means(gray: np.ndarray, geom: Geometry) -> np.ndarray:
    """Mean of each module's central window, as DiffQRCoder's SRL reads it.

    The window is [center - r, center + r) with r = ceil(s / 6), the same as
    RegionMeanFilter in diffqrcoder/losses/scanning_robust_loss.py.
    """
    n, s, p = geom.n, geom.module_size, geom.padding
    grid = gray[p : p + n * s, p : p + n * s]
    modules = grid.reshape(n, s, n, s)
    center, radius = s // 2, -(-s // 6)
    window = slice(center - radius, center + radius)
    return modules[:, window, :, window].mean(axis=(1, 3))


def otsu_threshold(gray: np.ndarray) -> float:
    """The gray level that best splits the image into two classes."""
    hist, edges = np.histogram(gray, bins=256, range=(0.0, 1.0))
    weight = np.cumsum(hist)
    mean = np.cumsum(hist * edges[:-1])
    total, total_mean = weight[-1], mean[-1]
    between = (total_mean * weight - mean * total) ** 2 / np.maximum(
        weight * (total - weight), 1)
    return float(edges[np.argmax(between)])


def read_modules(
    image: Image.Image, geom: Geometry, reader: str = "window"
) -> np.ndarray:
    """Read the module grid; 1 means dark.

    window: SRL's central-window mean against 0.5. It is the reading that the
        released guidance optimizes, and the default.
    center_otsu: the center pixel against one global Otsu threshold. It
        overcounts on textured images, so use it only as a contrast.
    """
    gray = to_gray(image)
    s = geom.module_size
    centers = geom.padding + s * np.arange(geom.n) + s // 2
    if reader == "window":
        return (window_means(gray, geom) <= 0.5).astype(np.uint8)
    if reader == "center_otsu":
        return (gray[np.ix_(centers, centers)] <= otsu_threshold(gray)).astype(np.uint8)
    raise ValueError(f"unknown reader {reader!r}; use one of {READERS}")


@dataclass
class BlockErrors:
    data: int  # wrong data codewords
    ecc: int  # wrong ECC codewords
    t: int  # correctable codeword errors

    @property
    def total(self) -> int:
        return self.data + self.ecc

    @property
    def usage(self) -> float:
        """Fraction of the RS budget used; above 1 the block cannot decode."""
        return self.total / self.t


def codeword_errors(
    read: np.ndarray, target: np.ndarray, cmap: CodewordMap
) -> list[BlockErrors]:
    """Count wrong codewords per block; a codeword is wrong if any module is.

    Masking flips the same modules in both grids, so the raw grids compare
    directly, without unmasking.
    """
    wrong = read != target
    result = []
    for b, (d, e) in enumerate(zip(cmap.data_len, cmap.ec_len)):
        in_block = cmap.block == b
        bad = np.unique(cmap.codeword[in_block & wrong])
        result.append(BlockErrors(int((bad < d).sum()), int((bad >= d).sum()), e // 2))
    return result


def region_errors(read: np.ndarray, target: np.ndarray, version: int) -> dict[str, int]:
    """Wrong modules per region; RS protects only data and ECC modules."""
    regions = function_regions(version)
    wrong = read != target
    return {name: int(wrong[regions == name].sum()) for name in np.unique(regions)}


class Decoders:
    """ZXing, and the OpenCV WeChat decoder when its model folder is given."""

    def __init__(self, wechat_dir: Path | None = None) -> None:
        self.wechat = None
        if wechat_dir is not None:
            import cv2

            names = ("detect.prototxt", "detect.caffemodel",
                     "sr.prototxt", "sr.caffemodel")
            files = [str(wechat_dir / name) for name in names]
            self.wechat = cv2.wechat_qrcode_WeChatQRCode(*files)

    def read(self, image: Image.Image) -> dict[str, list[str]]:
        rgb = np.asarray(image.convert("RGB"))
        found = {"zxing": [r.text for r in zxingcpp.read_barcodes(rgb)]}
        if self.wechat is not None:
            texts, _ = self.wechat.detectAndDecode(np.ascontiguousarray(rgb[..., ::-1]))
            found["wechat"] = list(texts)
        return found


def measure(image: Image.Image, target: np.ndarray, geom: Geometry,
            decoders: Decoders | None = None, text: str | None = None,
            readers: tuple[str, ...] = READERS) -> dict:
    """All measurements of one image; the ECC level comes from the target."""
    ecc, _ = read_format(target)
    cmap = codeword_map(geom.version, ecc)
    record: dict = {"version": geom.version, "ecc": ecc, "t": cmap.t}
    for reader in readers:
        read = read_modules(image, geom, reader)
        blocks = codeword_errors(read, target, cmap)
        record[reader] = {
            "blocks": [
                asdict(b) | {"total": b.total, "usage": b.usage} for b in blocks
            ],
            "max_usage": max(b.usage for b in blocks),
            "regions": region_errors(read, target, geom.version),
        }
    if decoders is not None:
        found = decoders.read(image)
        record["decoded"] = {name: (text in texts if text is not None else bool(texts))
                             for name, texts in found.items()}
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("image", type=Path)
    parser.add_argument("--qrcode", type=Path, required=True, help="clean target code")
    parser.add_argument("--qrcode-padding", type=int, help="default: 4 modules")
    parser.add_argument("--version", type=int, default=3)
    parser.add_argument("--module-size", type=int, default=20)
    parser.add_argument("--padding", type=int, default=78)
    parser.add_argument("--wechat", type=Path, help="WeChat model folder")
    parser.add_argument("--text", help="expected message; default: any decode counts")
    args = parser.parse_args()

    clean = Image.open(args.qrcode)
    s = args.module_size
    target_geom = Geometry(args.version, s, args.qrcode_padding or 4 * s)
    target = read_modules(clean, target_geom, "center_otsu")
    geom = Geometry(args.version, s, args.padding)
    decoders = Decoders(args.wechat)
    record = measure(Image.open(args.image), target, geom, decoders, args.text)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
