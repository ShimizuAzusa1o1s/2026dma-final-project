# Code Map: Released DiffQRCoder vs the Paper (task 3b)

This page maps the released code (`jwliao1209/DiffQRCoder` at `e24ea73`) to Alg. 1 of the paper (arXiv 2409.06355v3).
It lists where the code differs, and what each difference means for our RS-budget reward.
Paths are relative to `experiments/diffqrcoder/`.

## Pipeline

```
prompt, QR y ──► _run_stage1 (pipeline_diffqrcoder.py:28)
                 plain ControlNet, 40 DDIM steps ──► x̂  (stage-1 image)
                                                     │ only as ref_image
prompt, QR y ──► _run_stage2 (:92)                   ▼
                 for each step t (:337):
                   ε̂ = UNet + ControlNet(y)  (:372)
                   x̂₀ = VAE.decode(DDIM x₀ estimate)
                   g = ∇_z [λ₁·SRL(x̂₀, y) + λ₂·Percep(x̂₀, x̂)]   (:418)
                   ε̂ ← ε̂ + √(1−ᾱ_t)·g   (:431), then a DDIM step
                 optional SR-MPGD: SGD on z (:456) ──► final image
```

## Files

| File | Role |
|---|---|
| `diffqrcoder/pipeline_diffqrcoder.py` | `DiffQRCoderPipeline`: `_run_stage1`, `_run_stage2`, `__call__` (:504) |
| `diffqrcoder/srpg.py` | `ScanningRobustPerceptualGuidance`: the weighted loss and its gradient (`compute_score`, :31) |
| `diffqrcoder/losses/scanning_robust_loss.py` | SRL: pixel error, Gaussian weighting, module error mask |
| `diffqrcoder/losses/perceptual_loss.py` | VGG16 feature MSE against the stage-1 image |
| `run_diffqrcoder.py` | upstream CLI; keeps only the final image |
| `code/generate.py` | our runner; calls both stages and keeps both images |

## How SRL works in the code

1. Convert the image to gray, and compute a pixel error. For a dark module it is 2·relu(g − 0.45); for a light module it is 2·relu(0.65 − g) (`scanning_robust_loss.py:129`).
2. Weight the error with a 20 × 20 Gaussian per module, with σ = 1.5, min-max scaled, and cut below 0.1 (:27).
3. Read each module by the mean of its central window, and mask out modules that are already right with margin (:107). This is the early-stopping mask.
4. Average over all modules. So every wrong module costs the same, and the loss knows nothing about codewords or the RS budget.

## Differences from the paper

| Item | Paper | Released code | Effect for us |
|---|---|---|---|
| Perceptual gradient | LPIPS, with gradients | VGG MSE wrapped in `torch.tensor([...])` (`perceptual_loss.py:64`), so no gradient | λ₂ does nothing (B0.3). Guidance is SRL only. |
| Stage-2 ControlNet input | ỹ = QArt(x̂, y) | the original `y` (`pipeline_diffqrcoder.py:372`) | x̂ reaches stage 2 only through the dead perceptual term |
| Stage-2 start latent | forward-noised E(x̂) | new Gaussian noise (:292) | stage 2 is a fresh sample, not a refinement of x̂ |
| Guidance gate | only if error rate ≥ τ | every step (:418) | guidance runs even on readable codes |
| SRL thresholds | 0.5 | 0.45 and 0.65 (`scanning_robust_loss.py:131`) | a margin around 0.5 |
| SRL Gaussian | σ = ⌊(s − 1)/5⌋ = 3 | σ = 1.5, min-max scaled (`scanning_robust_loss.py:28`) | weight sums to 13.5, so the λ₁ scale differs |
| λ₁ | 500 | 500 as default | ruins about half the images; we use 150 (B0.1a) |
| SR-MPGD | SRL + 0.01·LPIPS, γ = 1000 | SRPG loss, SGD with lr 0.1, off by default (:456) | +11–17 SSR points, −0.15 to −0.51 CLIP-aes (Stage 4) |
| `--srmpgd_lr` | — | ignored, because `__call__` does not pass it (:572) | lr is fixed at 0.1 |
| Negative prompt | "easynegative" | the literal string (`run_diffqrcoder.py:52`) | no textual-inversion embedding |
| `__call__` | — | `@torch.no_grad()` (:503); guidance enables grad inside | call the stages under `no_grad`, as `code/generate.py` does |

## What this means for the RS-budget reward

- **The reward replaces the only working term.** If a relaxed RS loss replaces SRL, nothing pulls the image toward the prompt or the stage-1 image. Toy B (3g) must fix the perceptual term in both arms, or state this limitation.
- **The hook point is `srpg.compute_loss` (`srpg.py:25`).** It receives the decoded x̂₀, the binarized QR, and the stage-1 image after `crop_padding`. A budget-aware loss can replace it with the same signature.
- **SR-MPGD calls the same loss.** So a new loss changes both the guidance and the SR-MPGD step. Keep SR-MPGD off for Toy B (D17).
