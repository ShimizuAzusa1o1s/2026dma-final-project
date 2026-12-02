# QR Measurement Tool (task 3c)

`qr_measure.py` measures a generated QR image against its target code. It reports three things:
- **Module grid:** the module values read from the image, with two readers.
- **Codeword errors and RS-budget usage per block:** usage = wrong codewords / t, so a value above 1 means the block cannot decode.
- **Decode success:** with ZXing and, when its model folder is given, the OpenCV WeChat decoder.

It needs the codeword map in `../qr-codeword-map/`. It assumes an axis-aligned grid, which DiffQRCoder outputs have.

## Use

```bash
python qr_measure.py image.png --qrcode target.png --version 3 \
    --module-size 20 --padding 78 --wechat <wechat_model_dir> --text "Thanks reviewer!"
```

This prints one JSON record. Its `window` and `center_otsu` entries hold the per-block errors, `max_usage`, and the wrong modules per region. Its `decoded` entry holds one flag per decoder.
`--padding` is the distance in pixels from the image edge to the first module. It is 78 for B0 images (736 px, 20 px modules).
From Python, call `measure(image, target, Geometry(version, module_size, padding), decoders, text)`.

## Readers

| Reader | Rule | Status |
|---|---|---|
| `window` (default) | mean of the central window `[c − r, c + r)`, r = ⌈s/6⌉, dark if ≤ 0.5 | fails the decoder check rarely (2 of 246 decoded images); matches what SRL optimizes and the B0 maps |
| `center_otsu` | center pixel against a global Otsu threshold | fails the decoder check; keep only as a contrast |

**Decoder check.** If a decoder reads an image, the image truly has at most t wrong codewords. So a reader that counts more than t on a decoded image overcounts.
On the 240 B0 baseline images (both stages, `b0-srg150` and `b0-srg150-mpgd20`, 6 seeds each):

| Reader | Over t on ZXing-read images | Over t on WeChat-read images |
|---|---|---|
| `window` | 0 of 77 (max 5) | 0 of 144 (max 6) |
| center pixel, local 40 px mean (removed) | 30 of 77 (max 29) | 56 of 144 (max 32) |
| `center_otsu` | 5 of 77 (max 21) | 8 of 144 (max 22) |

A single center pixel is too noisy on textured art, so both center-pixel readers overcount. The check is one-sided: it cannot show that `window` never undercounts.

On the 200 images of the 100-prompt run (`b0-full`), `window` failed the check on 2 of 102 WeChat-read images, with counts of 23 and 18. In both, many wrong modules sit near the fixed 0.5 threshold in a mid-gray area, and WeChat's local threshold reads them correctly. So `window` can overcount single images; report split means, and check a result with `center_otsu` as well.
For that, the decoder's own sampled grid would be needed. The zxing-cpp 2.3 Python binding does not expose it.

## Notes

- A codeword is wrong if any of its 8 modules is wrong. Masking flips the same modules in the image and the target, so the grids compare without unmasking.
- RS does not protect function modules. Errors in finders, timing, alignment, format, or version count under `regions`, not in the budget.
- Erasures are not modeled. Every error counts as a full error, so t = ⌊(n − k)/2⌋.

## Checks

`python test_qr_measure.py <wechat_model_dir> <b0_outputs_dir>`:
1. On painted damage, with random module subsets of 1, 5, 13, and 14 codewords, both readers count the wrong data and ECC codewords exactly. Both decoders read the code at 13 errors and fail at 14.
2. A flipped finder module counts as 1 finder error and 0 codeword errors.
3. On 6 B0 images, the `window` reader reproduces the module means that B0 saved, within float16 rounding.
