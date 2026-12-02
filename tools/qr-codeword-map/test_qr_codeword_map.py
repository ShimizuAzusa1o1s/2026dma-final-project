"""Checks of the codeword map against the standard and against real decoders.

Run: python test_qr_codeword_map.py [path/to/wechat/models]
Without the WeChat model folder, the WeChat checks are skipped.
"""

import random
import sys
from pathlib import Path

import numpy as np
import zxingcpp
from PIL import Image

from qr_codeword_map import (
    ECC_LEVELS,
    MAX_VERSION,
    block_layout,
    codeword_map,
    function_regions,
    raw_data_modules,
    read_codewords,
    read_format,
)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SCALE, QUIET = 10, 4  # pixels per module and quiet-zone modules for rendering
_ZXING_LEVEL = {"L": 1, "M": 2, "Q": 3, "H": 4}  # write_barcode ec_level codes


def check_tables() -> None:
    """Every symbol's blocks fill exactly the raw data capacity."""
    for version in range(1, MAX_VERSION + 1):
        is_data = function_regions(version) == "data"
        assert is_data.sum() == raw_data_modules(version), version
        for ecc in ECC_LEVELS:
            layout = block_layout(version, ecc)
            assert sum(d + e for d, e in layout) == raw_data_modules(version) // 8
            cmap = codeword_map(version, ecc)
            assert (cmap.block == -2).sum() == raw_data_modules(version) % 8
            sizes = np.bincount((cmap.block[cmap.block >= 0] * 1000
                                 + cmap.codeword[cmap.block >= 0]).ravel())
            assert set(sizes[sizes > 0].tolist()) == {8}, (version, ecc)
    print("tables: versions 1-10, all levels, capacity and 8 modules per codeword ok")


def read_text(modules: np.ndarray, version: int) -> bytes:
    """Decode a byte-mode message through the map, without RS correction.

    The data codewords must come back in block order and in codeword order,
    so this checks the block and codeword labels, which corruption cannot.
    """
    ecc, mask = read_format(modules)
    cmap = codeword_map(version, ecc)
    blocks = read_codewords(modules, cmap, mask)
    data = [cw for b, block in enumerate(blocks) for cw in block[: cmap.data_len[b]]]
    stream = "".join(f"{cw:08b}" for cw in data)
    assert stream[:4] == "0100", "expected byte mode"
    count_bits = 8 if version <= 9 else 16
    length = int(stream[4 : 4 + count_bits], 2)
    start = 4 + count_bits
    chunks = (stream[start + 8 * i : start + 8 * i + 8] for i in range(length))
    return bytes(int(chunk, 2) for chunk in chunks)


def check_thanks_reviewer() -> None:
    """The paper's code reads back as 'Thanks reviewer!' through the map."""
    path = REPO / "experiments/diffqrcoder/qrcodes/thanks_reviewer.png"
    image = np.asarray(Image.open(path).convert("L"))
    size, module, pad = 29, 20, 80
    centers = pad + module * np.arange(size) + module // 2
    modules = (image[np.ix_(centers, centers)] < 128).astype(np.uint8)
    ecc, mask = read_format(modules)
    assert (ecc, mask) == ("M", 4), (ecc, mask)
    text = read_text(modules, 3)
    assert text == b"Thanks reviewer!", text
    print(f"thanks_reviewer.png: V3-{ecc}, mask {mask}, text {text.decode()!r} ok")


def make_symbol(text: str, ecc: str) -> np.ndarray:
    image = np.asarray(zxingcpp.write_barcode(
        zxingcpp.BarcodeFormat.QRCode, text, 0, 0, 0, _ZXING_LEVEL[ecc]))
    return (image < 128).astype(np.uint8)


def render(modules: np.ndarray) -> np.ndarray:
    image = np.where(modules == 1, 0, 255).astype(np.uint8)
    image = np.kron(image, np.ones((SCALE, SCALE), np.uint8))
    return np.pad(image, QUIET * SCALE, constant_values=255)


class Decoders:
    def __init__(self, wechat_dir: Path | None) -> None:
        self.wechat = None
        if wechat_dir is not None:
            import cv2

            names = ("detect.prototxt", "detect.caffemodel",
                     "sr.prototxt", "sr.caffemodel")
            files = [str(wechat_dir / name) for name in names]
            self.wechat = cv2.wechat_qrcode_WeChatQRCode(*files)

    def read(self, image: np.ndarray) -> dict[str, list[str]]:
        found = {"zxing": [r.text for r in zxingcpp.read_barcodes(image)]}
        if self.wechat is not None:
            texts, _ = self.wechat.detectAndDecode(np.stack([image] * 3, axis=-1))
            found["wechat"] = list(texts)
        return found


def corrupt(modules: np.ndarray, cmap, picks: list[tuple[int, int]]) -> np.ndarray:
    """Invert all 8 modules of each picked (block, codeword), so each value changes."""
    out = modules.copy()
    for block, cw in picks:
        for r, c in cmap.modules_of(block, cw):
            out[r, c] ^= 1
    return out


def check_decoders(decoders: Decoders) -> None:
    """t errors in a block decode; t + 1 errors in one block fail.

    A wrong block assignment would put more than t errors into some block in
    the "t in every block" case, and a wrong module set would leave a picked
    codeword unchanged, so both cases test the map, not only the table.
    """
    rng = random.Random(0)
    # Byte-mode lengths that land on each symbol: V3-M holds 27-42 bytes,
    # V5-Q 47-60, and V7-M 107-122 (the next smaller symbol is full).
    cases = [(3, "M", 30), (5, "Q", 55), (7, "M", 115)]
    for version, ecc, length in cases:
        text = "".join(rng.choice("abcdefghij,.;") for _ in range(length))
        modules = make_symbol(text, ecc)
        assert modules.shape[0] == 17 + 4 * version, (version, modules.shape)
        assert read_format(modules)[0] == ecc
        assert read_text(modules, version) == text.encode(), (version, ecc)
        cmap = codeword_map(version, ecc)
        total = [d + e for d, e in zip(cmap.data_len, cmap.ec_len)]
        every_block = [(b, cw) for b, t in enumerate(cmap.t)
                       for cw in rng.sample(range(total[b]), t)]
        def decode(picks: list[tuple[int, int]]) -> dict[str, list[str]]:
            return decoders.read(render(corrupt(modules, cmap, picks)))

        results = {"t in every block": decode(every_block)}
        for b, t in enumerate(cmap.t):
            picks = [(b, cw) for cw in rng.sample(range(total[b]), t + 1)]
            results[f"t+1 in block {b}"] = decode(picks)
        for case, found in results.items():
            for name, texts in found.items():
                ok = text in texts
                expect = case == "t in every block"
                assert ok == expect, (version, ecc, case, name, texts)
        print(f"V{version}-{ecc}: {len(cmap.t)} blocks, t = {cmap.t}: "
              f"{' and '.join(results['t in every block'])} decode with t errors "
              f"per block and fail with t + 1 in any block, ok")


if __name__ == "__main__":
    wechat = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    check_tables()
    check_thanks_reviewer()
    check_decoders(Decoders(wechat))
    if wechat is None:
        print("WeChat checks skipped: pass the model folder to run them")
