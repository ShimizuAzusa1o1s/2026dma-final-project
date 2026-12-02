# QR Codeword Map (task 1d)

`qr_codeword_map.py` tells, for each module of a QR symbol, which Reed-Solomon block and codeword it carries, and which bit.
It follows ISO/IEC 18004 and supports versions 1–10 at all four ECC levels.

![V3-M codeword map](figures/codeword_map_v3_m.png)

## Use

```python
from qr_codeword_map import codeword_map

cmap = codeword_map(3, "M")      # the B0 code: 1 block, 44 data + 26 ECC, t = 13
cmap.block[r, c]                 # block index; -1 function module, -2 remainder bit
cmap.codeword[r, c]              # index in the block; >= cmap.data_len[b] is ECC
cmap.bit[r, c]                   # 7 = most significant bit
cmap.t                           # correctable codeword errors per block
cmap.modules_of(block, codeword) # the 8 (row, col) modules of one codeword
```

Other functions:
- `function_regions(version)`: label each module as finder, timing, alignment, format, version, or data.
- `read_format(modules)`: return the ECC level and mask from the format bits.
- `read_codewords(modules, cmap, mask)`: return the unmasked codeword values per block.

Module matrices use `[row, col]`, and 1 means dark.

## Figures

`python draw_codeword_map.py 3-M 5-Q` writes `figures/codeword_map_v3_m.png` and `figures/codeword_map_v5_q.png`.
Each block has one color. Data codewords are pale, ECC codewords are full color, and a thick line outlines each codeword.
V5-Q is the multi-block example: 4 blocks of unequal length (15, 15, 16, 16 data codewords), with t = 9 each.

## Checks

`python test_qr_codeword_map.py <wechat_model_dir>` needs numpy, Pillow, zxing-cpp, and opencv-contrib-python. The B0 environment has all four.

1. For versions 1–10 at every level, the blocks fill the data capacity exactly, and each codeword has 8 modules.
2. The paper's `thanks_reviewer.png` reads back as "Thanks reviewer!" through the map, with no RS correction.
3. For V3-M, V5-Q, and V7-M codes made by ZXing, the data codewords read back as the message. Then ZXing and WeChat decode with t wrong codewords in every block, and fail with t + 1 in any one block.

Two negative controls showed that the suite catches a map with rotated block labels and a map with one module swapped between codewords.

The ECC table covers versions 1–10. Only V3-M, V5-Q, and V7-M are checked against decoders. Add a case to `check_decoders` before you rely on another symbol.
