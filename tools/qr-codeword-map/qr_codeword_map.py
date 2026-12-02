"""Codeword-to-module map of a QR code (task 1d), following ISO/IEC 18004.

The map says, for each module of a version-V symbol, which RS block and which
codeword of that block it carries, and which bit of the codeword. Function
modules (finders, timing, alignment, format, version) carry no codeword.

Conventions: a module matrix is indexed [row, col], and 1 means dark.
"""

from dataclasses import dataclass

import numpy as np

ECC_LEVELS = ("L", "M", "Q", "H")
# Format-info code of each level (ISO 18004 Table 12)
_ECC_FORMAT_BITS = {"L": 1, "M": 0, "Q": 3, "H": 2}

# ECC codewords per block and number of blocks, versions 1-10 (ISO 18004 Table 9).
# The test suite checks every entry it uses against real decoders.
_ECC_PER_BLOCK = {
    "L": (7, 10, 15, 20, 26, 18, 20, 24, 30, 18),
    "M": (10, 16, 26, 18, 24, 16, 18, 22, 22, 26),
    "Q": (13, 22, 18, 26, 18, 24, 18, 22, 20, 24),
    "H": (17, 28, 22, 16, 22, 28, 26, 26, 24, 28),
}
_NUM_BLOCKS = {
    "L": (1, 1, 1, 1, 1, 2, 2, 2, 2, 4),
    "M": (1, 1, 1, 2, 2, 4, 4, 4, 5, 5),
    "Q": (1, 1, 2, 2, 4, 4, 6, 6, 8, 8),
    "H": (1, 1, 2, 4, 4, 4, 5, 6, 8, 8),
}
MAX_VERSION = 10

# Labels for function_regions(); data modules get "data", remainder bits "remainder".
REGIONS = ("finder", "timing", "alignment", "format", "version", "data", "remainder")


def symbol_size(version: int) -> int:
    return 17 + 4 * version


def alignment_positions(version: int) -> list[int]:
    """Row and column centers of the alignment patterns."""
    if version == 1:
        return []
    count = version // 7 + 2
    step = (version * 8 + count * 3 + 5) // (count * 4 - 4) * 2
    last = symbol_size(version) - 7
    return [6] + [last - i * step for i in reversed(range(count - 1))]


def function_regions(version: int) -> np.ndarray:
    """Label each module with its region name; data modules stay "data"."""
    n = symbol_size(version)
    region = np.full((n, n), "data", dtype=object)
    # Timing first, so finders, alignment, and format overwrite the shared ends.
    region[6, :] = "timing"
    region[:, 6] = "timing"
    centers = alignment_positions(version)
    for r in centers:
        for c in centers:
            # Alignment patterns never overlap a finder.
            if (r, c) in ((6, 6), (6, centers[-1]), (centers[-1], 6)):
                continue
            region[r - 2 : r + 3, c - 2 : c + 3] = "alignment"
    # Each finder with its separator fills an 8 x 8 corner.
    region[:8, :8] = "finder"
    region[:8, n - 8 :] = "finder"
    region[n - 8 :, :8] = "finder"
    for r, c in _format_positions(n)[0] + _format_positions(n)[1]:
        region[r, c] = "format"
    region[n - 8, 8] = "format"  # the dark module, always 1
    if version >= 7:
        region[: 6, n - 11 : n - 8] = "version"
        region[n - 11 : n - 8, : 6] = "version"
    return region


def _format_positions(n: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """(row, col) of format bits 0..14 in copy 1 and copy 2; bit 0 is the LSB."""
    copy1 = [(i, 8) for i in range(6)] + [(7, 8), (8, 8), (8, 7)]
    copy1 += [(8, 14 - i) for i in range(9, 15)]
    copy2 = [(8, n - 1 - i) for i in range(8)] + [(n - 15 + i, 8) for i in range(8, 15)]
    return copy1, copy2


def block_layout(version: int, ecc: str) -> list[tuple[int, int]]:
    """(data codewords, ECC codewords) of each block, short blocks first."""
    if not 1 <= version <= MAX_VERSION or ecc not in ECC_LEVELS:
        raise ValueError(f"unsupported symbol {version}-{ecc}")
    total = raw_data_modules(version) // 8
    blocks = _NUM_BLOCKS[ecc][version - 1]
    ec = _ECC_PER_BLOCK[ecc][version - 1]
    short = total // blocks
    num_long = total % blocks
    return [(short - ec, ec)] * (blocks - num_long) + [(short + 1 - ec, ec)] * num_long


def raw_data_modules(version: int) -> int:
    """Modules left for codewords and remainder bits after the function patterns."""
    result = (16 * version + 128) * version + 64
    if version >= 2:
        count = version // 7 + 2
        result -= (25 * count - 10) * count - 55
        if version >= 7:
            result -= 36
    return result


@dataclass
class CodewordMap:
    """Per-module codeword assignment of one symbol.

    block, codeword, bit: arrays of shape (n, n). block is -1 on function
    modules and -2 on remainder bits. codeword counts within its block, data
    codewords first, so codeword >= data_len[block] marks an ECC codeword.
    bit is 7 for the most significant bit.
    """

    version: int
    ecc: str
    block: np.ndarray
    codeword: np.ndarray
    bit: np.ndarray
    data_len: list[int]
    ec_len: list[int]

    @property
    def t(self) -> list[int]:
        """Correctable codeword errors per block, without erasures."""
        return [ec // 2 for ec in self.ec_len]

    def modules_of(self, block: int, codeword: int) -> list[tuple[int, int]]:
        rows, cols = np.nonzero((self.block == block) & (self.codeword == codeword))
        return list(zip(rows.tolist(), cols.tolist()))


def codeword_map(version: int, ecc: str) -> CodewordMap:
    layout = block_layout(version, ecc)
    data_len = [d for d, _ in layout]
    ec_len = [e for _, e in layout]
    # Transmission order: data codewords interleaved across blocks, then ECC.
    blocks = range(len(layout))
    order = [(b, i) for i in range(max(data_len)) for b in blocks if i < data_len[b]]
    order += [(b, data_len[b] + i) for i in range(ec_len[0]) for b in blocks]

    n = symbol_size(version)
    is_function = function_regions(version) != "data"
    block = np.full((n, n), -1, dtype=np.int16)
    codeword = np.full((n, n), -1, dtype=np.int16)
    bit = np.full((n, n), -1, dtype=np.int8)
    index = 0
    # Zig-zag over column pairs from the right; column 6 holds timing only.
    right = n - 1
    while right >= 1:
        if right == 6:
            right = 5
        upward = ((right + 1) & 2) == 0
        for step in range(n):
            row = n - 1 - step if upward else step
            for col in (right, right - 1):
                if is_function[row, col]:
                    continue
                if index < 8 * len(order):
                    block[row, col], codeword[row, col] = order[index // 8]
                    bit[row, col] = 7 - index % 8
                else:
                    block[row, col] = -2
                index += 1
        right -= 2
    return CodewordMap(version, ecc, block, codeword, bit, data_len, ec_len)


def mask_pattern(mask: int, n: int) -> np.ndarray:
    """1 where data mask `mask` flips the module (ISO 18004 Table 10)."""
    i, j = np.indices((n, n))
    conditions = (
        (i + j) % 2 == 0,
        i % 2 == 0,
        j % 3 == 0,
        (i + j) % 3 == 0,
        (i // 2 + j // 3) % 2 == 0,
        (i * j) % 2 + (i * j) % 3 == 0,
        ((i * j) % 2 + (i * j) % 3) % 2 == 0,
        ((i + j) % 2 + (i * j) % 3) % 2 == 0,
    )
    return conditions[mask].astype(np.uint8)


def format_bits(ecc: str, mask: int) -> int:
    """The 15-bit format word: 5 data bits, BCH(15, 5) check, XOR 0x5412."""
    data = _ECC_FORMAT_BITS[ecc] << 3 | mask
    rem = data
    for _ in range(10):
        rem = (rem << 1) ^ ((rem >> 9) * 0x537)
    return (data << 10 | rem) ^ 0x5412


def read_format(modules: np.ndarray) -> tuple[str, int]:
    """(ECC level, mask) from both format copies, by nearest valid word."""
    n = modules.shape[0]
    candidates = [(ecc, mask) for ecc in ECC_LEVELS for mask in range(8)]
    best = None
    for positions in _format_positions(n):
        word = sum(int(modules[r, c]) << i for i, (r, c) in enumerate(positions))
        for ecc, mask in candidates:
            distance = bin(word ^ format_bits(ecc, mask)).count("1")
            if best is None or distance < best[0]:
                best = (distance, ecc, mask)
    assert best is not None
    if best[0] > 3:
        raise ValueError(f"format info unreadable: {best[0]} bit errors")
    return best[1], best[2]


def read_codewords(
    modules: np.ndarray, cmap: CodewordMap, mask: int
) -> list[list[int]]:
    """Codeword values of each block, after the data mask is removed."""
    bits = modules.astype(np.uint8) ^ mask_pattern(mask, modules.shape[0])
    blocks = [[0] * (d + e) for d, e in zip(cmap.data_len, cmap.ec_len)]
    rows, cols = np.nonzero(cmap.block >= 0)
    for r, c in zip(rows, cols):
        value = int(bits[r, c]) << int(cmap.bit[r, c])
        blocks[cmap.block[r, c]][cmap.codeword[r, c]] |= value
    return blocks
