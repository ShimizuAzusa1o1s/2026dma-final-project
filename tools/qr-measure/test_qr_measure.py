"""Checks of the measurement tool on painted errors and on saved B0 maps.

Run: python test_qr_measure.py [wechat_model_dir] [b0_outputs_dir]
Checks that need a missing argument are skipped.
"""

import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from qr_measure import (
    READERS,
    Decoders,
    Geometry,
    codeword_errors,
    codeword_map,
    measure,
    read_modules,
    region_errors,
    window_means,
    to_gray,
)

REPO = Path(__file__).resolve().parents[2]
TARGET_PNG = REPO / "experiments/diffqrcoder/qrcodes/thanks_reviewer.png"
TEXT = "Thanks reviewer!"
GEOM = Geometry(version=3, module_size=20, padding=78)  # the B0 generation layout


def load_target() -> np.ndarray:
    return read_modules(Image.open(TARGET_PNG), Geometry(3, 20, 80), "center_otsu")


def paint(modules: np.ndarray, geom: Geometry) -> Image.Image:
    """Render a module grid in the B0 layout: black on white, 736 px wide."""
    s, p = geom.module_size, geom.padding
    pixels = np.kron(np.where(modules == 1, 0, 255), np.ones((s, s))).astype(np.uint8)
    return Image.fromarray(np.pad(pixels, p, constant_values=255))


def check_painted_errors(decoders: Decoders) -> None:
    """Exact codeword counts for painted errors, and decoding at t but not t + 1."""
    target = load_target()
    cmap = codeword_map(3, "M")
    clean = measure(paint(target, GEOM), target, GEOM, decoders, TEXT)
    for reader in READERS:
        assert clean[reader]["max_usage"] == 0, (reader, clean[reader])
        assert sum(clean[reader]["regions"].values()) == 0
    assert all(clean["decoded"].values()), clean["decoded"]

    rng = random.Random(1)
    for k in (1, 5, 13, 14):
        picks = rng.sample(range(70), k)
        damaged = target.copy()
        for cw in picks:
            # Flip a random non-empty subset of the codeword's 8 modules.
            cells = cmap.modules_of(0, cw)
            for r, c in rng.sample(cells, rng.randint(1, 8)):
                damaged[r, c] ^= 1
        record = measure(paint(damaged, GEOM), target, GEOM, decoders, TEXT)
        expect_data = sum(cw < 44 for cw in picks)
        for reader in READERS:
            block = record[reader]["blocks"][0]
            expected = (expect_data, k - expect_data)
            assert (block["data"], block["ecc"]) == expected, (k, block)
            assert record[reader]["regions"]["data"] > 0
            assert record[reader]["regions"]["finder"] == 0
        decodable = k <= 13
        decoded = record["decoded"]
        assert all(v == decodable for v in decoded.values()), (k, decoded)
        usage = record["window"]["max_usage"]
        print(f"painted {k:2d} wrong codewords ({expect_data} data): counted "
              f"exactly by all {len(READERS)} readers, usage {usage:.2f}, "
              f"decoded {decoded}, ok")

    # A finder error is outside RS: no codeword error, but a region error.
    damaged = target.copy()
    damaged[3, 3] ^= 1
    read = read_modules(paint(damaged, GEOM), GEOM)
    assert sum(b.total for b in codeword_errors(read, target, cmap)) == 0
    assert region_errors(read, target, 3)["finder"] == 1
    print("finder module flip: 0 codeword errors, 1 finder error, ok")


def check_b0_maps(outputs: Path) -> None:
    """The window reader reproduces the module means that B0 saved."""
    maps = sorted(outputs.glob("b0-srg150/dev/*_modules.npz"))[:6]
    assert maps, f"no B0 maps under {outputs}"
    for path in maps:
        final_name = path.name.replace("_modules.npz", "_final.png")
        image = Image.open(path.with_name(final_name))
        ours = window_means(to_gray(image), GEOM)
        saved = np.load(path)["final"].astype(np.float32)
        # B0 stored float16, so allow its rounding error.
        assert np.abs(ours - saved).max() < 2e-3, path.name
    print(f"B0 maps: window means match {len(maps)} saved maps "
          "within float16 rounding, ok")


if __name__ == "__main__":
    wechat = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    check_painted_errors(Decoders(wechat))
    if len(sys.argv) > 2:
        check_b0_maps(Path(sys.argv[2]))
    else:
        print("B0 map check skipped: pass the outputs folder to run it")
