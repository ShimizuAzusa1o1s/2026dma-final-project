# Experiments

All runs use the fixed settings, splits, and metrics in `docs/plan.md`.
SSR columns list ZXing first and the OpenCV WeChat decoder second (decision D7).
Dev has 18 examples (P1–P6 × seeds 0–2). Confirmation has 12 examples (C1–C4 × seeds 0–2).
M₀ is the provisional center region of 9 × 9 modules. Results stay empty until the runs end.

## B0.0 — Smoke run (task 3a)

### Question

Does the released pipeline load and run on one GPU, and what runtime and VRAM does one example need?

### Method

- Baseline: `code/configs/b0_paper.json`
- Change: none. One example only (P1, seed 0).
- Runs: `b0-smoke` (seed 0)
- Checks: both images are saved, and neither image is black from the safety checker. Both decoders read the QR target and report its ECC level and mask (D5). The job log records seconds per stage and peak GPU memory.

### Result

| Run | Stage 1 time | Stage 2 time | Peak VRAM |
|---|---|---|---|
| b0-smoke | 2.4 s | 8.9 s | 14.3 GB |

Job 928580 on one H200 (driver 580.65.06) took 35 s, including model loading and evaluation.

| Output | SSR (ZXing / WeChat) | Module error (data / M₀) | CLIP-aes | CLIP score |
|---|---|---|---|---|
| stage 1 | 0 / 0 | 6.3% / 1.2% | 6.48 | 0.306 |
| final | 0 / 0 | 3.5% / 0.0% | 3.90 | 0.178 |

### Analysis

The pipeline, the evaluator, and the offline caches work end to end, so the setup check passes.
The target code is ECC M with mask 4, which matches the paper.

However, the one example shows a quality problem. The final image is oversaturated and blurred, and it has lost the scene, so CLIP-aes falls from 6.48 to 3.90.
SRPG lowers the module error from 6.3% to 3.5%, but neither decoder reads the final image.
The stage-1 image, from QR Monster v2 at scale 1.35, shows no visible QR structure.
The authors' demo (`outputs/demo2_pycon.png`) is clean and scannable, but it uses λ₁ = 50, λ₂ = 20, ControlNet scale 1.05, and the repo's default ControlNet path.

Inferred: λ₁ = 500 is too strong for the released SRL. Its Gaussian kernel is min-max scaled, so its weights sum to 13.5, not 1 (`scanning_robust_loss.py:28-35`). The paper does not state how its kernel is normalized. If the paper's kernel sums to 1, the released loss is about 13.5 times larger, and the paper's λ₁ does not carry over.
This is one example, so it cannot fix a setting. It is a reason to calibrate before B0.1.

## B0.1a — Calibration

### Question

Which λ₁ and ControlNet version give the released code a usable baseline, and does `code/generate.py` reproduce the authors' demo?

### Method

- Baseline: `code/configs/b0_cal_paper.json` (b0-paper on dev, seed 0, 6 examples)
- Changes, one per run:
    - `b0-cal-srg150`: λ₁ 500 → 150
    - `b0-cal-srg50`: λ₁ 500 → 50, the value in `demo2.sh`
    - `b0-cal-cn-v1`: QR Monster v2 → v1
- Runner check: `b0-cal-demo2` copies `demo2.sh` with the `run_diffqrcoder.py` defaults. It uses `qrcodes/pycon.png`, seed 1, and separate noise per stage. Compare it with `outputs/demo2_pycon.png` by eye, because the GPU differs.
- Images: `results/<run>/dev.grid.jpg` and `results/<run>/images/dev/`.
- With 6 examples, this run only screens settings. The chosen setting is confirmed on all 30 examples in B0.1.

### Result

Job 931446 took 6.5 min on one H200. Final-image SSR counts examples, and the stage-1 SSR of the v2 runs is 2/6 (ZXing) and 4/6 (WeChat).

| Run | Final SSR (ZXing / WeChat) | Module error, stage 1 → final | CLIP-aes, stage 1 → final |
|---|---|---|---|
| b0-cal-paper | 3/6 / 5/6 | 1.7% → 0.9% | 5.59 → 4.58 |
| b0-cal-srg150 | 3/6 / 6/6 | 1.7% → 0.2% | 5.59 → 5.55 |
| b0-cal-srg50 | 3/6 / 6/6 | 1.7% → 0.2% | 5.59 → 5.46 |
| b0-cal-cn-v1 | 1/6 / 6/6 | 19.9% → 1.4% | 5.63 → 4.00 |
| b0-cal-demo2 | 0/1 / 0/1 | 14.8% → 3.9% | 4.88 → 4.95 |

### Analysis

**λ₁ = 500 damages the image.** Three of six final images (P1, P5, P6) are oversaturated and blurred, and CLIP-aes falls by 1.0.
With λ₁ = 150 or 50, every final image stays clean, WeChat reads all six, and CLIP-aes stays within 0.13 of stage 1.
The two lower values do not differ on these 6 examples. So the proposal is to run both on all 30 examples in B0.1 and to let the decision rule choose.

**QR Monster v2 is the right ControlNet (D3 holds).** With v1, stage 1 has 19.9% module errors, and SRPG then wrecks 4 of 6 images to fix them.
With v2, stage 1 already follows the code (1.7% errors), so SRPG only needs small changes.

**The runner check is inconclusive, and it points to v2.** With v1, the `demo2.sh` copy gives a stage-1 image with no visible code and a final image that does not decode.
However, the authors' `outputs/demo2_pycon.png` has the same style as our v2 snake (P2): rose patterns inside the finders and a clean module grid.
Inferred: the authors' local `checkpoints/control_v1p_sd15_qrcode_monster` held v2 weights. A rerun of `demo2` with v2 tests this.

**Stage 1 and the final image differ in composition.** In `b0-cal-demo2`, which uses separate noise per stage as released, the final snake has no link to the stage-1 snake. This matches the claim that stage 1 does not reach stage 2. B0.3 still tests it directly.

**ZXing is stricter than WeChat.** ZXing reads 3/6 final images where WeChat reads 5/6 or 6/6. The paper's qr-verify uses WeChat, so WeChat SSR is the number to compare with the paper. ZXing shows how robust the code is for a second decoder.

**The forced-back fraction in M₀ carries little information here.** Stage 1 has almost no wrong modules in M₀ (v2: 0.2% after SRPG), so the fraction is 1.0 in every v2 run. It becomes useful in Toy B, where M holds an object.

## B0.1 — Baseline with calibrated settings

### Question

What SSR, module error rate, and CLIP-aes does the released DiffQRCoder code reach with a calibrated λ₁, and is λ₁ = 150 or λ₁ = 50 better?

### Method

- Configs: `code/configs/b0_srg150.json` and `code/configs/b0_srg50.json`. They are `b0-paper` with λ₁ = 150 or λ₁ = 50, after B0.1a.
- Runs: `b0-srg150` and `b0-srg50` (seeds 0, 1, 2), job 932207
- Decision: paired bootstrap of `b0-srg50` against `b0-srg150` on dev WeChat SSR and dev CLIP-aes, then a check on the confirmation set.
- Reference values from the paper, Table 7: Stage-1-only SSR 60%, CLIP-aes 7.07. Two-stage with λ₁ = 500, λ₂ = 0: SSR 88%.
- Hand-off: the images and the 29 × 29 module maps go to the 3d owner for the quick Step 0 run.

### Result

Job 932207 took 13.5 min on one H200. Stage 1 is the same in both runs, because they share z_T and differ only in stage 2.
Per example, stage 1 takes 1.8 s, stage 2 takes 9.0 s, and peak VRAM is 14.3 GB.

| Run, split | SSR (ZXing / WeChat) | Module error, data (stage 1 → final) | CLIP-aes (stage 1 → final) |
|---|---|---|---|
| stage 1, dev | 22% / 67% | 1.68% | 5.64 |
| b0-srg150, dev | 50% / **94%** | 1.68% → 0.12% | 5.64 → 5.27 |
| b0-srg50, dev | 44% / 83% | 1.68% → 0.24% | 5.64 → 5.46 |
| stage 1, confirmation | 0% / 0% | 6.32% | 6.41 |
| b0-srg150, confirmation | 17% / **58%** | 6.32% → 0.41% | 6.41 → 6.01 |
| b0-srg50, confirmation | 0% / 8% | 6.32% → 1.56% | 6.41 → 6.26 |

Paired bootstrap, `b0-srg50` minus `b0-srg150`:

| Metric | Dev Δ, 95% CI | Confirmation Δ, 95% CI |
|---|---|---|
| WeChat SSR | −0.11, [−0.28, 0.00] | −0.50, [−0.75, −0.25] |
| ZXing SSR | −0.06, [−0.28, 0.17] | — |
| CLIP-aes | +0.20, [0.06, 0.34] | +0.25, [0.12, 0.38] |

CLIP score, dev, stage 1 → final: 0.238 → 0.229 (λ₁ = 150) and 0.238 → 0.231 (λ₁ = 50).
Forced-back fraction in M₀: 1.0 where defined. Stage 1 has almost no wrong M₀ modules, so this measure carries little information for B0.

### Analysis

**λ₁ = 150 is the baseline.** λ₁ = 50 gives better aesthetics, and both splits agree on that.
However, it scans worse: on confirmation, WeChat SSR falls from 58% to 8%, and that interval excludes zero.
The decision rule adopts a change only if the confirmation set does not move against it, so λ₁ = 50 is not adopted.
This is the robustness–aesthetics trade-off that the guide expects. A λ₁ sweep would give a curve, not one point.

**The baseline is far below the paper's SSR on scenes.** The paper reports 99% SSR with SR-MPGD on its GPT-4 prompts.
Here, λ₁ = 150 without SR-MPGD reaches 94% on the single-object dev prompts but only 58% on the scene prompts of the confirmation set.
Stage 1 already struggles on scenes (6.3% module errors against 1.7% on dev), and SRPG does not close the gap. B0.2 tests whether SR-MPGD does.

**SRPG lowers aesthetics, as expected.** CLIP-aes falls by 0.37 on dev and 0.40 on confirmation from stage 1 to the final image.
This cost is the room that an RS-aware reward could recover.

## B0.1b — Runner check with ControlNet v2

`b0-cal-demo2-v2` repeats `demo2.sh` with QR Monster v2. Its final image matches the authors' `outputs/demo2_pycon.png` almost exactly: the same two snakes, roses inside the finders, and a white frame on wood. Both decoders read it.
So `code/generate.py` reproduces the released code, and the authors' demo used v2 weights. The stage-1 snake has a different composition from the final snake, which fits the claim that stage 1 does not reach stage 2.

## B0.2 — SR-MPGD on

### Question

Does SR-MPGD with 20 iterations raise SSR over B0.1, and how much CLIP-aes does it cost?

### Method

- Baseline: `code/configs/b0_srg150.json` (the B0.1 result)
- Change: `srmpgd_num_iteration` from null to 20.
- Runs: `b0-srg150-mpgd20` (seeds 0, 1, 2), job 932899
- Reference value from the paper, Table 7: SSR 100% with SR-MPGD.
- Note: the released SR-MPGD uses SGD with lr 0.1 on 100 · λ₁ · SRL, so its step on SRL is 0.1 · 100 · 150 = 1500. The paper uses γ = 1000.

### Result

| Run | Dev SSR (ZXing / WeChat) | Dev CLIP-aes | Confirmation SSR (ZXing / WeChat) |
|---|---|---|---|
| b0-srg150 | 50% / 94% | 5.27 | 17% / 58% |
| b0-srg150-mpgd20 | 61% / 100% | 5.12 | 17% / 75% |

Job 932899 took 11.3 min with B0.3. SR-MPGD adds 2.1 s per example (stage 2: 9.0 s → 11.1 s), and peak VRAM stays at 14.4 GB.
It drives the module error rate to 0.0% on both splits.

| Metric | Dev Δ, 95% CI | Confirmation Δ, 95% CI |
|---|---|---|
| WeChat SSR | +0.06, [0.00, 0.17] | +0.17, [0.00, 0.42] |
| CLIP-aes | −0.15, [−0.22, −0.08] | −0.53, [−0.74, −0.33] |

B0.5 on `b0-srg150-mpgd20` dev: WeChat reads all 18. ZXing fails 7, all with 0 wrong modules.

### Analysis

**SR-MPGD is not adopted into the default baseline.** It raises SSR, but neither interval excludes zero, so the rule does not support the gain.
It lowers CLIP-aes on both splits, and both intervals exclude zero. On the scene prompts, the loss is 0.53, larger than the whole SRPG cost of 0.40 in B0.1.
In `results/b0-srg150-mpgd20/confirmation.grid.jpg`, the final images read more as QR codes: modules become flatter and blockier, and the ramen and the coffee shop lose detail.

The paper's headline result uses SR-MPGD, so the team should report both variants: `b0-srg150` (SRPG) and `b0-srg150-mpgd20` (SRPG + SR-MPGD).

**ZXing still fails 7 of 18 images with zero wrong modules.** So SR-MPGD fixes module values, but it does not fix what ZXing objects to. This supports the B0.5 finding.

## B0.3 — Effect of λ₂

### Question

Does the perceptual guidance scale λ₂ change the final image at all in the released code?

### Method

- Baseline: `code/configs/b0_srg150.json` (the B0.1 result)
- Change: `perceptual_guidance_scale` from 3 to 0.
- Runs: `b0-srg150-pg0` (seeds 0, 1, 2), dev set only, job 932899
- Prediction: the final images are identical pixel for pixel, because `PerceptualLoss` detaches its output (`diffqrcoder/losses/perceptual_loss.py:64`).
- Check: the maximum absolute pixel difference between `b0-srg150` and `b0-srg150-pg0` for each example.
- Why it matters: if the prediction holds, Toy B (3g) needs a working perceptual term. Otherwise, a relaxed RS loss inside the budget leaves no guidance at all.

### Result

| Run | Max pixel difference | Dev SSR (ZXing / WeChat) |
|---|---|---|
| b0-srg150 | — | 50% / 94% |
| b0-srg150-pg0 | 46–229 per example | 56% / 100% |

Stage-1 images: maximum pixel difference 0, so stage 1 is deterministic.

Rerun check, same config (λ₁ = 150, seed 0, 6 dev prompts) in two jobs, `b0-cal-srg150` and `b0-srg150`: final images differ by up to 222 levels. The same holds for λ₁ = 500 (`b0-smoke` and `b0-cal-paper`, P1: 45 levels).

Gradient check on CPU (`diffqrcoder.losses.PerceptualLoss` on random 64 × 64 images): the loss has `requires_grad=False` and `grad_fn=None`. The gradient of λ₂·P + (x²).mean() is identical for λ₂ = 3 and λ₂ = 0, with a difference of 0.0.

### Analysis

**The prediction holds, but the pixel test cannot show it.** Stage 2 is not deterministic: the same config and z_T give final images that differ by up to 222 levels between jobs.
So the λ₂ difference (up to 229) is the same size as rerun noise, and the pixel test is inconclusive.
The gradient check settles the question at the code level: `PerceptualLoss` returns a detached value, so λ₂ cannot change the guidance. The B0.3 differences are rerun noise.

**Stage-2 nondeterminism.** Inferred: the backward pass through the UNet and the VAE decoder uses non-deterministic CUDA kernels, such as atomic adds in convolution gradients, and the 40 guided steps amplify the small differences.
At the metric level, the rerun gap is small. On the 6 shared examples, mean CLIP-aes moves by 0.04 (at most 0.13 per example), WeChat SSR does not move, and ZXing SSR keeps its mean but flips single examples.
Every decision in B0.1 and B0.2 rests on differences larger than this gap.

**Consequence for Toy B (3g).** The released guidance has no working perceptual term. If the relaxed RS loss replaces SRL, guidance inside the budget is zero, and the comparison becomes SRL against plain ControlNet.
So Toy B needs a decision: fix the perceptual term (for example, LPIPS with gradients) in both arms, or state that the comparison has no perceptual anchor.

## B0.5 — Failure analysis

### Question

Where do the wrong modules of the failed decodes lie, and do ZXing and WeChat fail on the same images?

### Method

- Input: the module maps and scores of `b0-srg150` and `b0-srg50`. No GPU and no new images.
- Script: `code/failures.py`. It labels each module as finder (with separators), format (with the dark module), timing, alignment, or data. The region sizes are 192, 31, 26, 25, and 567, which sum to 29² = 841.
- Per example: wrong modules per region for stage 1 and the final image, plus both decoder results.
- Per split: decoder agreement counts and the mean wrong modules per region for read and failed images.
- Images: `results/<run>/<split>.failures.jpg` shows every final image that a decoder fails. Its wrong modules are outlined by region: red finder, orange format, yellow timing, magenta alignment, cyan data.
- Out of scope: wrong codewords per block and budget usage, which need the codeword map (tasks 1d and 3c).

Test on `b0-cal-paper` (6 dev examples, λ₁ = 500):

- P1 fails both decoders. It has 23 wrong finder modules: the bottom-left finder is gone, so neither decoder can locate the code.
- P5 fails only ZXing, with 2 wrong data modules and no wrong function modules. So module errors do not explain every ZXing failure. Inferred: ZXing is more sensitive to color and contrast than to module values.

### Result

Agreement counts final images. "WeChat only" means WeChat reads the code and ZXing fails.

| Run, split | Both / WeChat only / ZXing only / none | Mean wrong data modules, ZXing failed vs read | Mean wrong data modules, WeChat failed vs read |
|---|---|---|---|
| b0-srg150, dev | 9 / 8 / 0 / 1 | 0.56 vs 0.78 | 1.0 vs 0.65 |
| b0-srg150, confirmation | 2 / 5 / 0 / 5 | 2.6 vs 0.5 | 4.2 vs 0.86 |
| b0-srg50, dev | 7 / 8 / 1 / 2 | 1.2 vs 1.38 | 0.67 vs 1.4 |
| b0-srg50, confirmation | 0 / 1 / 0 / 11 | 8.9 vs — | 9.6 vs 2.0 |

Function-module errors are rare in every run: at most 2.0 finder modules on average, and only in `b0-srg50` confirmation.

### Analysis

**Most decode failures are not module errors.** In `b0-srg150` dev, ZXing fails 9 of 18 images. Yet those images have fewer wrong modules (0.56) than the images it reads (0.78), and no wrong function modules.
So our module reader, which copies SRL's central-window reading at threshold 0.5, says these codes are nearly perfect, while ZXing cannot read them.
Only on the confirmation scenes do failed images carry clearly more wrong modules (4.2 against 0.86 for WeChat).

**The ZXing failures share decorated finders.** In `results/b0-srg150/dev.failures.jpg`, the failed images look like clean codes, but their finder centers hold apples, roses, the moon, or tomatoes.
Inferred: ZXing locates a code by scanning for the 1:1:3:1:1 finder ratio, and decoration inside the finder breaks that scan. WeChat uses a CNN detector, so it is more tolerant.

**Consequence for the team (tasks 3c, 3d, 3e).** A budget measure built on SRL's module reading would report almost no used RS budget for these images, but a real decoder still fails on half of them.
So the 3d gate should count errors with a decoder-faithful reading, or report decoder failures next to the budget numbers. Otherwise, the gate can pass on a measurement that misses the real failure cause.
Finder and format modules sit outside RS, as the guide says. These results add that their *appearance*, not only their bit value, decides detection.

## B0.4 — ControlNet version (dropped)

### Question

Do QR Monster v1 and v2 give different SSR or CLIP-aes under the paper settings?

### Method

- Baseline: `code/configs/b0_paper.json`
- Change: ControlNet weights from v2 to v1.
- Runs: `b0-cn-v1` (seeds 0, 1, 2), dev set only

### Result

| Run | Dev SSR (ZXing / WeChat) | Dev CLIP-aes |
|---|---|---|
| b0-paper | | |
| b0-cn-v1 | | |

### Analysis

Pending.

## Stage 4 — Seed gap, budget, and frozen config

### Question

Do the B0.1 and B0.2 decisions survive a second set of seeds? Does the baseline fit the budget of a full run?

### Method

- Runs: `b0-srg150-seeds345` and `b0-srg150-mpgd20-seeds345`. Each copies its base config with seeds 3, 4, 5 instead of 0, 1, 2. Job 934848 ran them from the team repo at commit 3fb2d6b.
- Seed gap: the absolute difference of each run-level metric between seeds 0–2 and seeds 3–5.
- Pooled bootstrap: B0.2 again, on both seed sets together (36 dev and 24 confirmation examples).
- Budget: per-example time and peak VRAM from the 60 B0.1 and B0.2 examples, plus disk use on `/work`.

### Result

Seed gap, as seeds 0–2 → seeds 3–5:

| Run, split | WeChat SSR | ZXing SSR | CLIP-aes |
|---|---|---|---|
| b0-srg150, dev | 94% → 83% | 50% → 61% | 5.27 → 5.32 |
| b0-srg150, confirmation | 58% → 58% | 17% → 25% | 6.01 → 5.87 |
| b0-srg150-mpgd20, dev | 100% → 100% | 61% → 67% | 5.12 → 5.16 |
| b0-srg150-mpgd20, confirmation | 75% → 75% | 17% → 25% | 5.48 → 5.38 |

So the seed gap is at most 0.11 for SSR and 0.14 for CLIP-aes.

Pooled B0.2, `b0-srg150-mpgd20` − `b0-srg150`:

| Metric | Dev Δ, 95% CI | Confirmation Δ, 95% CI |
|---|---|---|
| WeChat SSR | +0.11, [0.03, 0.22] | +0.17, [0.04, 0.33] |
| CLIP-aes | −0.15, [−0.20, −0.11] | −0.51, [−0.69, −0.33] |

Budget on one H200:

| Item | `b0-baseline` | `b0-baseline-mpgd20` |
|---|---|---|
| Time per example | 10.8 s | 12.9 s |
| Peak VRAM | 14.4 GB | 14.4 GB |
| Disk per example | 1.5 MB | 1.5 MB |

B0.5 on the new seeds: in `b0-srg150-mpgd20-seeds345` confirmation, WeChat fails 3 of 12 images, and all 3 have zero wrong modules.

### Analysis

**B0.1 holds.** The λ₁ = 50 loss on confirmation SSR (−0.50) is far above the seed gap, and so is its CLIP-aes gain on dev (+0.20 against a dev gap of 0.05).

**B0.2 changes.** With 6 seeds, the SR-MPGD gain in WeChat SSR excludes zero on dev, and confirmation agrees. The dev gain (+0.11) equals the dev seed gap, so it is at the noise limit. The confirmation gain (+0.17) repeats in both seed sets. The CLIP-aes cost is far above the seed gap on both splits.
So SR-MPGD is a real trade-off, not a free gain or a free loss: it buys about 11–17 points of SSR for 0.15–0.51 of CLIP-aes. The decision rule cannot pick a side, because the two metrics move in opposite directions.

**Budget.** The baseline is far inside one H200: it uses 10% of the VRAM, and 300 examples take about 55 min plus about 3 min of model loading and scoring. A full run fits the `8gpus` partition, and splitting the prompts over 8 jobs brings it under 10 min.

**B0.5 holds and widens.** Module-perfect images can fail even WeChat. So module reading, SRL's or ours, is not enough to predict decoding.

### Addendum — RS-budget bound (no codeword map)

The code is V3-M, so its one RS block corrects t = 13 codeword errors. Each of the 567 data-region modules belongs to at most one codeword, so the count of wrong data modules is an upper bound on the count of wrong codewords. The exact count needs the codeword map of task 1d.
"Near-miss" modules have a central-window mean within 0.1 of the 0.5 threshold. Counts use both seed sets of `b0-srg150` (60 images).

| Split | Stage 1 wrong, mean / max | Final wrong, mean / max | Final near-miss, mean / max |
|---|---|---|---|
| dev (36) | 8.2 / 40 | 0.61 / 2 | 5.5 / 21 |
| confirmation (24) | 36.2 / 109 | 2.04 / 11 | 13.8 / 39 |

- After stage 2, every image is within the budget: at most 11 of 13 even with the loose bound, and 2 of 13 on average for scenes. With SR-MPGD, the count is 0 for all 60 images.
- Yet 14 of 60 final images fail WeChat and 35 fail ZXing, all within the budget. So in the baseline, decoding fails for reasons outside the RS budget, such as detection and sampling.
- On scenes, stage 1 has 36 wrong data modules on average. The bound cannot show that this exceeds t. However, 36 modules spread at random over 70 codewords would hit about 28 codewords, and stage-1 SSR on scenes is 0%. So stage 1 very likely exceeds the budget on scenes, and stage 2's main job is to pull those images back within t.
- Images that WeChat fails have about twice the near-miss modules of read images (14.6 against 7.1). This is a correlation only, because scenes have both more near-misses and more failures.

The exact count in B0.6 replaces this bound.

## B0.6 — RS-budget usage, Step 0 (task 3d)

### Question

How much of the RS budget does DiffQRCoder use? The guide's gate asks this: if the baseline already uses most of the budget, over-correction is weak, and the team rethinks the direction.

### Method

- Tools: `tools/qr-codeword-map/` (task 1d) and `tools/qr-measure/` (task 3c). Both have tests against ZXing and WeChat.
- Recipe: `code/run.sh budget-b0 <config>`, no GPU. It writes `results/<run>/<split>.budget.jsonl` and `.budget.json`.
- Runs: the frozen baseline (`b0-srg150` with seeds 0–5) and its SR-MPGD variant, 60 images each. Both stages are measured.
- Count: wrong codewords in the one V3-M block, where a codeword is wrong if any of its 8 modules is. Usage is that count / t, with t = 13.
- Reader: `window`, SRL's central-window mean. It was the only reader that passed the decoder check: it never counts more than t on an image that a decoder reads. Center-pixel readers counted up to 32 on decoded images, which is impossible.
- Scale: 10 prompts × 6 seeds. The guide's full run uses 100 prompts.

### Result

Baseline (`b0-srg150`, 6 seeds), window reader:

| Split | Stage | Wrong codewords, mean / median / max | Mean usage | Images over t |
|---|---|---|---|---|
| dev (36) | stage 1 | 5.97 / 3 / 26 | 46% | 5 |
| dev (36) | final | 0.61 / 0 / 2 | 5% | 0 |
| confirmation (24) | stage 1 | 21.3 / 17.5 / 48 | 163% | 15 |
| confirmation (24) | final | 1.83 / 1 / 6 | 14% | 0 |

With SR-MPGD, every final image has 0 wrong codewords.

Decoder failures among final baseline images, all within the budget:

| Split | WeChat fails | ZXing fails |
|---|---|---|
| dev (36) | 4 | 16 |
| confirmation (24) | 10 | 19 |

Figure: `results/b0-budget/budget_histogram.png` (`code/budget_figure.py`).

### Analysis

**Gate input: DiffQRCoder leaves most of the RS budget unused.** After stage 2, a final image uses 5% of the budget on average for single objects and 14% for scenes, and at most 46%. With SR-MPGD it uses none. Stage 1 often exceeds t on scenes, so the guidance does pull images back within the budget, and then keeps pushing far past what RS needs. This is the over-correction that the project's hypothesis predicts, so Step 0 supports a **go**.

**However, the slack is RS slack, not decoding slack.** Every decoder failure happens within the budget: 14 of 60 for WeChat and 35 of 60 for ZXing. So something other than codeword errors stops the decoders, such as finder detection (B0.5). A reward that spends the slack can raise aesthetics only if it keeps that other part intact. The gate metric should therefore pair budget usage with decoder SSR.

**Limits.**
1. The window reader can only be shown not to overcount. If decoders sample differently, the true usage could be higher.
2. There are 10 prompts and one code (V3-M). The guide's full run needs 100 prompts.
3. Erasures are not modeled, so t = 13 is the error-only budget.

## B0.7 — RS-budget usage, full run (task 3d)

### Question

Does the Step 0 result hold on the guide's full scale of 100 prompts?

### Method

- Config: `code/configs/b0_full.json`, the frozen `b0_baseline` with only `run`, `prompts`, `splits`, and `seeds` changed.
- Prompts: `code/configs/prompts_full.json`, 100 new prompts. The `objects` split (O01–O50) holds one centered object each, across animals, food, tools, and plants. The `scenes` split (S01–S50) holds full scenes, across nature, cities, interiors, and fantasy. None repeats a B0 prompt.
- Seed: 0 only, so each prompt gives one image. The B0 seed gap (0.11 SSR) applies to split-level means.
- Job: 938467 (`8gpus`, 1 GPU), then `budget-b0` and `fail-b0` on the login node. The first try, job 938192, stopped at argument parsing, because `generate.py` and `evaluate.py` accepted only the splits `dev` and `confirmation`. Both scripts now accept any split that the config lists.
- Decision rule for the gate (fixed before the result): over-correction holds if the mean final budget use is at most 50% in both splits.

### Result

Job 938467 ran 100 images in 1 job. Stage 2 took 8.9 s per image, with 14.3 GB peak VRAM.

Wrong codewords per image (t = 13), `window` reader, with the `center_otsu` mean as a pessimistic contrast:

| Split | Stage | Mean / median / max | Mean usage | Over t | `center_otsu` mean usage |
|---|---|---|---|---|---|
| objects (50) | stage 1 | 12.6 / 10 / 43 | 97% | 19 | 143% |
| objects (50) | final | 0.70 / 0 / 3 | 5% | 0 | 32% |
| scenes (50) | stage 1 | 14.1 / 12 / 40 | 109% | 22 | 169% |
| scenes (50) | final | 1.58 / 1 / 23 | 12% | 1 | 46% |

Decoders and aesthetics on final images:

| Split | WeChat SSR | ZXing SSR | CLIP-aes, stage 1 → final |
|---|---|---|---|
| objects | 0.74 | 0.40 | 5.66 → 5.35 |
| scenes | 0.68 | 0.20 | 6.29 → 5.60 |

Under `window`, 29 of the 31 WeChat failures and 69 of the 70 ZXing failures are within the budget.

Figure: `results/b0-full/budget_histogram.png`.

### Analysis

**Gate decision: go.** The mean final usage is 5% for objects and 12% for scenes, far below the 50% rule. The pessimistic `center_otsu` reader gives 32% and 46%, which also pass. So the result does not depend on the reader choice. It reproduces Step 0 (5% and 14%) on 100 new prompts.

**The guidance overshoots by a wide margin.** Stage 1 is over t for 41 of 100 images, and SRPG brings all but one back within t. However, it does not stop at t: the median final image has 0 wrong codewords for objects and 1 for scenes. Meanwhile CLIP-aes falls by 0.31 for objects and 0.69 for scenes. This is the cost that a budget-aware reward could recover.

**RS slack is not decoding slack.** Almost every decoder failure is within the budget, as in B0.6. Failed WeChat images have more wrong finder modules than read images (0.94 against 0.32). So the gate metric must pair budget usage with decoder SSR, and the reward must protect the finders.

**Reader correction.** The `window` reader failed the decoder check on 2 of the 102 WeChat-read images: S36 final (23 counted) and O21 stage 1 (18 counted). The symbol is not inverted, because the inverted read counts 70. Instead, 29 of S36's 66 wrong modules lie within 0.05 of the fixed 0.5 threshold, in a mid-gray blue sky. WeChat thresholds locally, so it reads them correctly. So `window` is not a per-image upper bound, and B0.6's statement that it passed the check holds only on the 60 B0 images. The split means are robust, because both readers pass the gate.

**Limits.**
1. One seed per prompt, so a single image's count is noisy. The split means are the result.
2. One code (V3-M, t = 13) and no erasures.
3. The prompts were written for this run, not drawn from a public benchmark.
