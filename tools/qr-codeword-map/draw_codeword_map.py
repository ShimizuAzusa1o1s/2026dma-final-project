"""Draw a codeword map: color each module by block, outline each codeword.

Run: python draw_codeword_map.py 3-M 5-Q
Writes figures/codeword_map_v<version>_<level>.png next to this file.
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from qr_codeword_map import CodewordMap, codeword_map

CELL = 28
MARGIN = 16
# Okabe-Ito colors, distinct under common color-vision deficiencies
BLOCK_COLORS = ["#E69F00", "#56B4E9", "#009E73", "#CC79A7",
                "#0072B2", "#D55E00", "#F0E442", "#999999"]
FUNCTION_GRAY = (215, 215, 215)
REMAINDER_GRAY = (110, 110, 110)
INK = (30, 30, 30)


def tint(hex_color: str, amount: float) -> tuple[int, int, int]:
    """Mix a color toward white; amount 0 keeps it, 1 gives white."""
    rgb = [int(hex_color[i : i + 2], 16) for i in (1, 3, 5)]
    r, g, b = (round(c + (255 - c) * amount) for c in rgb)
    return r, g, b


def codeword_id(cmap: CodewordMap) -> np.ndarray:
    """One integer per codeword, -1 outside codewords, for outline tests."""
    return np.where(cmap.block >= 0, cmap.block * 1000 + cmap.codeword, -1)


def draw(cmap: CodewordMap) -> Image.Image:
    n = cmap.block.shape[0]
    ident = codeword_id(cmap)
    font = ImageFont.load_default()
    legend_rows = 2 + len(cmap.data_len)
    width = 2 * MARGIN + n * CELL
    height = 2 * MARGIN + n * CELL + 24 + legend_rows * 18
    image = Image.new("RGB", (width, height), "white")
    pen = ImageDraw.Draw(image)

    def box(r: int, c: int) -> tuple[int, int, int, int]:
        x, y = MARGIN + c * CELL, MARGIN + r * CELL
        return x, y, x + CELL, y + CELL

    for r in range(n):
        for c in range(n):
            b = cmap.block[r, c]
            if b >= 0:
                # Data codewords are pale; ECC codewords use the full color.
                is_data = cmap.codeword[r, c] < cmap.data_len[b]
                color = BLOCK_COLORS[b % len(BLOCK_COLORS)]
                fill = tint(color, 0.6 if is_data else 0.0)
            elif b == -2:
                fill = REMAINDER_GRAY
            else:
                fill = FUNCTION_GRAY
            pen.rectangle(box(r, c), fill=fill, outline=(255, 255, 255))
    # Thick lines where two neighboring modules belong to different codewords.
    for r in range(n):
        for c in range(n):
            if ident[r, c] < 0:
                continue
            x0, y0, x1, y1 = box(r, c)
            if c + 1 == n or ident[r, c + 1] != ident[r, c]:
                pen.line([(x1, y0), (x1, y1)], fill=INK, width=2)
            if c == 0 or ident[r, c - 1] != ident[r, c]:
                pen.line([(x0, y0), (x0, y1)], fill=INK, width=2)
            if r + 1 == n or ident[r + 1, c] != ident[r, c]:
                pen.line([(x0, y1), (x1, y1)], fill=INK, width=2)
            if r == 0 or ident[r - 1, c] != ident[r, c]:
                pen.line([(x0, y0), (x1, y0)], fill=INK, width=2)
    # Label each codeword at the module that holds its most significant bit.
    rows, cols = np.nonzero(cmap.bit == 7)
    for r, c in zip(rows, cols):
        b, cw = cmap.block[r, c], cmap.codeword[r, c]
        label = f"{cw}" if cw < cmap.data_len[b] else f"e{cw - cmap.data_len[b]}"
        x0, y0, _, _ = box(r, c)
        pen.text((x0 + 3, y0 + 8), label, fill=INK, font=font)

    y = MARGIN + n * CELL + 12
    title = (f"V{cmap.version}-{cmap.ecc}: {len(cmap.data_len)} block(s), "
             f"t = {', '.join(map(str, cmap.t))}. Label: data codeword index, "
             f"or eK for ECC codeword K, at its first bit.")
    pen.text((MARGIN, y), title, fill=INK, font=font)
    for b, (d, e) in enumerate(zip(cmap.data_len, cmap.ec_len)):
        y += 18
        color = BLOCK_COLORS[b % len(BLOCK_COLORS)]
        pen.rectangle((MARGIN, y, MARGIN + 12, y + 12), fill=tint(color, 0.6))
        pen.rectangle((MARGIN + 14, y, MARGIN + 26, y + 12), fill=tint(color, 0.0))
        pen.text((MARGIN + 34, y), f"block {b}: {d} data (pale) + {e} ECC (full)",
                 fill=INK, font=font)
    y += 18
    pen.rectangle((MARGIN, y, MARGIN + 12, y + 12), fill=FUNCTION_GRAY)
    pen.rectangle((MARGIN + 14, y, MARGIN + 26, y + 12), fill=REMAINDER_GRAY)
    pen.text((MARGIN + 34, y), "function patterns (light), remainder bits (dark)",
             fill=INK, font=font)
    return image


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent / "figures"
    out_dir.mkdir(exist_ok=True)
    for spec in sys.argv[1:] or ["3-M", "5-Q"]:
        version, ecc = spec.split("-")
        path = out_dir / f"codeword_map_v{version}_{ecc.lower()}.png"
        draw(codeword_map(int(version), ecc)).save(path)
        print(path)
