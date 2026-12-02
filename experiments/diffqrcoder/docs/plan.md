# Plan

Status: **stages 1–3 done on 2026-12-02.** The B0 work lives in `experiments/diffqrcoder/` of the private team repo `ShimizuAzusa1o1s/2026dma-final-project`.

Team guide: "Working Guide: Aesthetic QR-Code Final Project" (https://claude.ai/artifact/YbSVdMNa423ffHDbboSL6H).

## Goal

Run the official DiffQRCoder code end to end with the paper's settings, and measure the quality of its outputs on a few prompts.
This covers guide task 3a (environment and run guide with runtime and VRAM) and records the result of task 3b (code map and differences from the paper).
It also produces the images and module-level error maps that task 3d needs for the quick Step 0 run before the reward meeting.

The metrics are scan success rate (SSR) with two decoders, CLIP aesthetic score (CLIP-aes), and module error rates.
The target is a sanity check against the paper, not a new result. Paper Table 7 reports Stage-1-only SSR 60%, two-stage SSR 88%, and SSR 100% with SR-MPGD.

Out of scope: Toy A and Toy B (3f, 3g). Tasks 1d, 3c, and 3d were added on 2026-12-02 (D19), because no member had taken them.
This plan saves outputs in a form that those tasks can read directly.

## Timeline

The reward meeting window ends on 2026-12-02, and the gate is on 2026-12-11.
So B0.0 and B0.1 come first, because the quick Step 0 run needs their images. B0.2 to B0.4 can run after the meeting.

## Baseline definition (task 3b result)

The released code differs from the paper (arXiv 2409.06355v3, Alg. 1). The plan runs the released code, so these deviations are part of the baseline.

| Item | Paper | Released code |
|---|---|---|
| Stage-2 ControlNet input | ỹ = QArt(x̂, y) | original QR `y` (`diffqrcoder/pipeline_diffqrcoder.py:372`) |
| Stage-2 start latent | forward-noised E(x̂) | new Gaussian noise (`pipeline_diffqrcoder.py:292`) |
| Perceptual loss | LPIPS | VGG16 feature MSE (`diffqrcoder/losses/perceptual_loss.py:62`) |
| Perceptual gradient | flows | detached by `torch.tensor([...])` (`perceptual_loss.py:64`) |
| Guidance gate | only if error rate ≥ τ | every step (`pipeline_diffqrcoder.py:418`) |
| SRL thresholds | 0.5 | 0.45 and 0.65 (`diffqrcoder/losses/scanning_robust_loss.py:131`) |
| SRL Gaussian | σ = ⌊(s−1)/5⌋ = 3 | σ = 1.5, min-max scaled (`scanning_robust_loss.py:28`) |
| SR-MPGD | SRL + 0.01·LPIPS(x, x₀), γ = 1000 | SRPG loss vs x̂, SGD lr 0.1, off by default (`pipeline_diffqrcoder.py:455`) |
| `--srmpgd_lr` | — | ignored, because `__call__` does not pass it (`pipeline_diffqrcoder.py:572`) |
| Negative prompt | "easynegative" | the literal string, no embedding loaded (`run_diffqrcoder.py:52`) |

Two consequences matter for the team:

- The stage-1 image very likely cannot change the stage-2 output, because its only path is the detached perceptual loss. B0.3 tests this claim.
- The guide says that the guidance has two terms, SRL and LPIPS, and that our reward replaces only SRL. In the released code the perceptual term gives no gradient. So inside the RS budget, a relaxed RS loss would give no guidance at all, and Toy B (3g) would compare SRL with plain ControlNet. B0.3 decides whether Toy B needs a working perceptual term.

## Data splits

There is no training. Each example is one (prompt, seed) pair on one fixed QR code.

| Split | Source | Size | Role |
|---|---|---|---|
| dev | prompts P1–P6 below, seeds 0, 1, 2 | 18 | Decisions |
| confirmation | prompts C1–C4 below, seeds 0, 1, 2 | 12 | Check decisions |

QR code: `qrcodes/thanks_reviewer.png`, the paper's message. It is 740 px, which is 29 modules × 20 px plus an 80 px quiet zone, so version 3.
The guide's key fact applies: V3-M has one block with 26 ECC codewords, so t = 13 (see D5 for the ECC check).

Dev prompts:

- P1 `Winter wonderland, fresh snowfall, evergreen trees, cozy log cabin, smoke rising from chimney, aurora borealis in night sky.` (repo default)
- P2 `A purple snake` (`demo2.sh`)
- P3 `A single red apple on a wooden table, centered, soft studio lighting`
- P4 `A white ceramic teacup on a saucer, centered, plain light background`
- P5 `A small sailboat in the middle of a calm blue sea, top view`
- P6 `A full moon in the center of a dark night sky over mountains`

Confirmation prompts:

- C1 `A cozy coffee shop interior with warm lights and wooden furniture`
- C2 `A Japanese garden with a red bridge over a koi pond in autumn`
- C3 `A futuristic city skyline at night with neon lights`
- C4 `A bowl of ramen with an egg and green onions, top view, centered`

P3–P6 and C4 hold one centered object. So their center region previews the region M of Toy B before task 3e fixes it.

## Fixed settings

These come from the paper, and every B0 run uses them unless its factor says otherwise.

| Setting | Value | Source |
|---|---|---|
| SD checkpoint | Cetus-Mix Whalefall2 fp16 | paper Sec. 4.1, `run_diffqrcoder.py:20` |
| ControlNet | QR Code Monster (see D3) | paper Sec. 4.1 |
| Sampler, steps | DDIM, 40 | paper Sec. 4.1 |
| CFG scale | 7.5 | repo default, paper does not state it |
| ControlNet scale | 1.35 | paper Sec. 4.1, Table 8 |
| λ₁ (`-srg`), λ₂ (`-pg`) | 500, 3 | paper Sec. 4.3, λ₂ inferred from Table 7 |
| Module size, padding | 20 px, 78 px at 736 px | paper, resize from 740 to 736 |
| SR-MPGD | off (B0.1), 20 iterations (B0.2) | iteration count not in paper (D8) |

## Runner

`code/generate.py` calls `_run_stage1` and `_run_stage2` exactly as `DiffQRCoderPipeline.__call__` does, and it saves both images. The `diffqrcoder/` package stays unchanged.
One change is proposed in D11: draw the initial latent z_T once and pass it to both stages.
Then the stage-1 image is a ControlNet-only output from the same z_T as the final image. That pairing makes "modules that SRPG forces back" measurable per module.
If B0.3 confirms that stage 1 has no effect on stage 2, this change does not alter the distribution of the final image.

## Metrics

The guide asks for four quantities in the toys. B0 measures the ones that do not need the codeword map.

| Quantity | B0 measure | Source |
|---|---|---|
| Decode success | SSR with ZXing and the OpenCV WeChat decoder (D7), each scored by exact match of the message | guide, Job 3 |
| Module errors | module error rate on all data modules and on the center region M₀ | repo module reader (`scanning_robust_loss.py:107`) |
| Forced back | fraction of modules in M₀ wrong in stage 1 and right in the final image | needs D11 |
| Object quality | CLIP score of the M₀ crop against the prompt | guide, Job 3 |
| Aesthetics | CLIP-aes (LAION predictor on CLIP ViT-L/14) on the full image | paper |
| Budget usage | not measured here. Task 3c computes it from the saved module maps. | guide, task 3c |

M₀ is a provisional center region of 9 × 9 modules (rows and columns 10–18). It avoids the finder, timing, and alignment patterns of version 3. Task 3e replaces it with the agreed M.

Each run writes these files:

- `results/<run>/<set>.metrics.json` with the aggregates
- `results/<run>/<set>.scores.jsonl` with the per-example scores
- the images and a per-example module map, a 29 × 29 array of read bits, under `/work/b12705048/diffqrcoder/outputs/<run>/` for task 3c

## Decision rule

Adopt a change only if its 95% paired-bootstrap dev interval excludes zero and the confirmation set does not move against it.
Treat a gap below the seed gap as noise.

With 18 dev examples, one SSR flip moves the mean by 5.6 points, so the bootstrap interval will be wide.
So B0 is mainly descriptive. The rule applies to B0.2, and its outcome only decides whether the 3d full run uses SR-MPGD.

## Stages

- [x] 1 Setup — environment, weights, `code/` runner and evaluator, smoke run (B0.0)
- [x] 2 Plan — this document, after approval
- [x] 3 Experiment loop — B0.1a, B0.1, B0.2, B0.3, B0.5
- [x] 4 Fix config — `code/configs/b0_baseline.json` and `code/configs/b0_baseline_mpgd20.json`, frozen on 2026-12-02 (D17)
- [x] 5 Report — `docs/run_guide.md` (3a) and `docs/code_map.md` (3b), drafted on 2026-12-02 for the next sync

## Experiments

| ID | Question | Factor | Baseline config |
|---|---|---|---|
| B0.0 | Does the pipeline run on one GPU, and what are its runtime and VRAM? (3a) | none, 1 prompt, 1 seed | `code/configs/b0_paper.json` |
| B0.1a | Which λ₁ and ControlNet version suit the released code, and does the runner reproduce the authors' demo? | λ₁ 500 → 150 → 50; ControlNet v2 → v1; `demo2.sh` copy | `code/configs/b0_cal_paper.json` |
| B0.1 | What SSR, module errors, and CLIP-aes does the released code reach with a calibrated λ₁, and which λ₁ is better? | λ₁ 150 vs 50 | `code/configs/b0_srg150.json`, `b0_srg50.json` |
| B0.2 | Does SR-MPGD raise SSR, and at what CLIP-aes cost? | SR-MPGD off → 20 iterations | the B0.1 winner |
| B0.3 | Does λ₂ change the output at all? | λ₂ 3 → 0 | the B0.1 winner |
| B0.5 | Where do the wrong modules of failed decodes lie, and do the two decoders fail on the same images? | none, no GPU, runs on saved module maps | B0.1 runs |
| ~~B0.4~~ | Dropped: B0.1a already showed that v2 beats v1 (1.7% vs 19.9% stage-1 module errors). | — | — |

B0.3 passes if the final images are identical pixel for pixel, which confirms the detach bug.

## Work plan after approval

1. Create a uv environment under `/work/b12705048/diffqrcoder/.venv` with Python 3.10 and `requirements.txt`. Replace `opencv-python` with `opencv-contrib-python` of the same version, because the WeChat decoder lives in the contrib build. Add `zxing-cpp`, `open_clip_torch`, and `huggingface_hub`.
2. Prefetch the weights on the login node into `/work/b12705048/diffqrcoder/hf-cache`: Cetus-Mix (about 2 GB), QR Monster (about 1.5 GB), VGG16 (0.5 GB), and CLIP ViT-L/14 with the aesthetic head (about 1 GB). The total is below 10 GB.
3. Write `code/generate.py`, `code/evaluate.py`, `code/run.sh` with the recipes `infer-b0` and `eval-b0`, and `code/nano4.sbatch`.
4. Validate the batch script with `sbatch --test-only`, then submit B0.0 on `8gpus`, 1 GPU, 30 min. This needs approval (D10).
5. Run B0.1 on `8gpus`, 1 GPU, 1 h. Hand its images and module maps to the 3d owner.
6. Run B0.2 to B0.4 in one more 1 h job.

## Decisions

The user approved every recommended option on 2026-12-02.

- 2026-12-02 — D1 Project location: `docs/`, `code/`, and `results/` live in this clone on branch `b0-baseline`. They move into the team's shared repo when it exists. Reason: the guide asks for one repo for all tools, and that repo does not exist yet.
- 2026-12-02 — D1 updated: the B0 work moved into the private team repo `ShimizuAzusa1o1s/2026dma-final-project` as `experiments/diffqrcoder/`. A subtree merge keeps the released code's history and the three B0 commits. Reason: the user asked for one repo that syncs across workspaces, and chose a private repo over a public fork, because the docs hold the team's plan.
- 2026-12-02 — D2 Baseline: the released code as is, bugs included. Reason: it is the code that others can run, and the deviations table records its gaps.
- 2026-12-02 — D3 ControlNet: QR Monster v2 (the `v2/` subfolder). Reason: the paper uses v2. Inferred: the repo default path holds v1.
- 2026-12-02 — D4 Negative prompt: the literal "easynegative". Reason: the released code passes it as text.
- 2026-12-02 — D5 QR code: `qrcodes/thanks_reviewer.png`. B0.0 reads its ECC level and mask. Reason: it is the paper's message, and the 1d encoder does not exist yet.
- 2026-12-02 — D6 Toy set: 6 dev and 4 confirmation prompts with 3 seeds, so 30 examples per run.
- 2026-12-02 — D7 Decoders: ZXing (`zxing-cpp`) and ZBar. The login node has no `libzbar` and no `apt`, so the fallback applies: the OpenCV WeChat decoder replaces ZBar. Reason: the paper's qr-verify is built on the WeChat decoder.
- 2026-12-02 — D8 SR-MPGD: 20 iterations. Reason: the paper gives no number.
- 2026-12-02 — D9 Environment and weights: a uv environment and about 5 GB of weights under `/work/b12705048/diffqrcoder/`. Approved.
- 2026-12-02 — D10 First submission of `code/nano4.sbatch` for B0.0. Approved.
- 2026-12-02 — D11 Shared initial latent: one z_T goes to both stages, so stage 1 is a paired ControlNet-only reference.
- 2026-12-02 — D12 Hardware: an H200 on nano4. Reason: the NTUCSIE meow1 server has an issue. So the 3a run guide reports H200 runtime and VRAM, not 4090 numbers.
- 2026-12-02 — D13 Center region M₀: the central 9 × 9 modules, rows and columns 10–18, until task 3e fixes M.
- 2026-12-02 — B0.1 calibration: λ₁ = 500 is dropped, and B0.1 compares λ₁ = 150 with λ₁ = 50. Reason: B0.1a, where λ₁ = 500 damaged 3 of 6 images.
- 2026-12-02 — D15 Baseline λ₁ = 150. Reason: B0.1, where λ₁ = 50 lowered confirmation WeChat SSR from 58% to 8% (CI [−0.75, −0.25]). λ₁ = 50 had better CLIP-aes, so a λ₁ sweep can later trace the trade-off curve.
- 2026-12-02 — D16 SR-MPGD stays off in the default baseline. Reason: B0.2, where its SSR gain had intervals that touch zero (dev [0.00, 0.17]) and its CLIP-aes loss excluded zero on both splits (confirmation −0.53, [−0.74, −0.33]). The team reports `b0-srg150-mpgd20` as a second baseline variant, because the paper's headline uses SR-MPGD.
- 2026-12-02 — D17 Frozen baseline (Stage 4). `b0-baseline` is `b0-srg150` (SRPG, λ₁ = 150, QR Monster v2, SR-MPGD off). `b0-baseline-mpgd20` is `b0-srg150-mpgd20`. Only `run`, `prompts`, `splits`, `seeds`, and `limit` may change. D16 is revised: with 6 seeds, SR-MPGD's SSR gain excludes zero (dev +0.11, [0.03, 0.22]; confirmation +0.17, [0.04, 0.33]), so the reason "intervals touch zero" no longer holds. SR-MPGD is a trade-off, because it also costs 0.15–0.51 CLIP-aes. Both configs stay frozen. The user confirmed `b0-baseline` as the primary, because Toy B replaces the guidance loss and SR-MPGD would apply SRL again after it.
- 2026-12-02 — D18 Conventions from the user. (1) Docs and scripts assume a personal GPU without Slurm; nano4 is an appendix. `code/env.sh` picks `WORK` from `B0_WORK`, else `/work/$USER/diffqrcoder` on nano4, else `~/b0-work`. (2) File names use underscores, and folder names use dashes. So configs are `b0_<...>.json`, while run names stay dashed, because each run names the folder `results/<run>/`. The tag `b0-frozen-2026-12-02` still holds the old dashed config names, and each `metrics.json` from before the rename records the old config path.
- 2026-12-02 — D19 Tasks 1d, 3c, and 3d. The user assigned them here, because no member had taken them. The tools live in `tools/qr-codeword-map/` and `tools/qr-measure/` at the repo root, because the toys and the reward reuse them. The 1d multi-block example is V5-Q. The budget counts use the `window` reader, the only one that passed the decoder check; two center-pixel readers overcounted on decoded images.
- 2026-12-02 — D14 Failure analysis: add B0.5 with steps 1–2 only. It counts wrong modules by region (finder, format, timing, alignment, data) and checks decoder agreement. Reason: codeword and budget counts belong to member A's tasks 1d and 3c, so B0 does not duplicate them.

## Progress log

- 2026-12-02 — Compared the released code with the paper and recorded the deviations above (task 3b). Drafted this plan against the team guide. Nothing ran.
- 2026-12-02 — User approved all recommended decisions. Created branch `b0-baseline`.
- 2026-12-02 — Built the uv environment `/work/b12705048/diffqrcoder/.venv` (Python 3.10.22, torch 2.6.0+cu124, diffusers 0.32.2) from `code/requirements_b0.txt`. Prefetched 6.1 GB of weights with `code/prefetch.sh`.
- 2026-12-02 — Login-node checks passed. The target code reads "Thanks reviewer!" with ZXing and WeChat. It is ECC M with mask 4, so it matches the paper (D5). It has 567 data modules, as version 3 requires. The module reader finds 0 errors on the clean code after the 740 → 736 resize. The pipeline loads offline in 12 s with no safety checker.
- 2026-12-02 — Switched CLIP to `ViT-L-14-quickgelu`, because open_clip warned that the OpenAI weights need QuickGELU.
- 2026-12-02 — Submitted B0.0 as job 928157 (`8gpus`, 1 GPU, 30 min). It failed after 25 s in the stage-2 postprocess, because the decoded image still required grad. The released `__call__` runs under `@torch.no_grad()` (`pipeline_diffqrcoder.py:503`), and `code/generate.py` called the stages without it. Wrapped both stage calls in `torch.no_grad()`, which matches the released behavior.
- 2026-12-02 — Resubmitted B0.0 as job 928580. It completed in 35 s: stage 1 takes 2.4 s, stage 2 takes 8.9 s, and peak VRAM is 14.3 GB. The final image is degraded (CLIP-aes 6.48 → 3.90) and does not decode, so B0.1 waits for a user decision on calibration (see `docs/experiment.md`, B0.0).
- 2026-12-02 — User chose calibration first (B0.1a) and asked for the images of every run in the repository. Added `code/collect.py`: the `b0` recipe now copies images into `results/<run>/images/` (ignored by git) and draws `results/<run>/<split>.grid.jpg`. Prefetched ControlNet v1 (1.4 GB). Submitted B0.1a as job 931446 (`8gpus`, 1 GPU, 30 min) with five configs.
- 2026-12-02 — B0.1a finished in 6.5 min. λ₁ = 500 damaged 3 of 6 images (CLIP-aes 5.59 → 4.58). λ₁ = 150 and λ₁ = 50 kept every image clean, and WeChat read 6/6 for both. QR Monster v1 gave 19.9% stage-1 module errors, against 1.7% for v2. The `demo2.sh` copy with v1 did not reproduce the authors' image, whose style matches our v2 output. Next step waits for the user.
- 2026-12-02 — User approved the proposal: B0.1 with λ₁ = 150 and λ₁ = 50 on all 30 examples, a `demo2` rerun with v2, then B0.2 and B0.3 with the B0.1 winner. B0.4 is dropped. `code/evaluate.py` now also writes `<split>.ssr_wechat.scores.jsonl` for the bootstrap. Submitted job 932207 (`8gpus`, 1 GPU, 45 min).
- 2026-12-02 — User asked about the guide's failure-mode work. B0 does not cover it: task 3e (numeric failure prediction and the α·t feasibility check) and the 3d budget gate both need the codeword map from task 1d. Proposed B0.5, a failure analysis without GPU (decision D14).
- 2026-12-02 — User chose B0.5 with steps 1–2 only. Wrote `code/failures.py` and tested it on `b0-cal-paper`. The region sizes sum to 841 and match version 3 (finder 192, format 31, timing 26, alignment 25, data 567). The `run.sh` recipe waits until job 932207 ends, because the job reads `code/run.sh` while it runs.
- 2026-12-02 — Job 932207 finished in 13.5 min. B0.1: λ₁ = 150 reached WeChat SSR 94% on dev and 58% on confirmation. λ₁ = 50 had higher CLIP-aes (+0.20, CI [0.06, 0.34]) but lower confirmation SSR (−0.50, CI [−0.75, −0.25]), so the rule keeps λ₁ = 150. The `demo2` rerun with v2 reproduced the authors' image, so the runner check passes.
- 2026-12-02 — Added the `fail-b0` recipe and ran B0.5 on both B0.1 runs on the login node. Most ZXing failures show no more module errors than read images, and their finders are decorated. Submitted B0.2 and B0.3 as job 932899 (`8gpus`, 1 GPU, 45 min).
- 2026-12-02 — Job 932899 finished in 11.3 min. B0.2: SR-MPGD raised WeChat SSR (dev 94% → 100%, confirmation 58% → 75%, intervals touch zero) and lowered CLIP-aes (confirmation −0.53, interval excludes zero), so it stays off by default (D16). B0.3: final images differ for λ₂ = 3 and λ₂ = 0, but identical configs also differ by up to 222 levels between jobs, so stage 2 is not deterministic. A CPU gradient check confirmed that `PerceptualLoss` returns a detached value. Stage 3 is complete.
- 2026-12-02 — Committed stage 3 on `b0-baseline` (f7016e6, 151c947, 6870a49). Imported the branch into the private team repo as `experiments/diffqrcoder/` and pushed `main`. The working copy is now `/home/b12705048/workspace/2026dma-final-project/experiments/diffqrcoder`. The old clone `/home/b12705048/workspace/diffqrcoder` was checked against this repo (all 14 commits, every tracked file, every image copy) and deleted later the same day. The image copies were restored with `collect-b0`, and the regenerated grids match the committed ones.
- 2026-12-02 — Stage 4. Job 934848 (`8gpus`, 1 GPU) reran both baseline variants with seeds 3–5. Seed gap: at most 0.11 SSR and 0.14 CLIP-aes. B0.1 holds. On 6 seeds, B0.2 becomes a trade-off (D17). Budget: 10.8 s and 14.4 GB per example. Froze `b0-baseline` and `b0-baseline-mpgd20`.
- 2026-12-02 — Stage 5. Wrote `docs/run_guide.md` (3a) and `docs/code_map.md` (3b). Fixed two line citations in the deviations table (`:372`, `:52`). The user asked about the RS budget: from the module maps, every final image stays within t = 13 by an upper bound, while decoders still fail. See the Stage 4 addendum in `docs/experiment.md`.
- 2026-12-02 — Applied D18: renamed 18 configs, `code/requirements_b0.txt`, and the two new docs to underscores, and updated every reference. Made `code/env.sh` portable, and rewrote `docs/run_guide.md` for a personal GPU. Moved the session to the team repo and deleted the old clone after a full check.
- 2026-12-02 — Changed example IDs from `P1-s0` to `P1_s0` (D18), because each ID starts a file name. `code/generate.py` writes the new form. A one-off script renamed 975 existing output files and rewrote 77 records under `$WORK/outputs/` and `results/`. Then `collect-b0` and `fail-b0` redrew the grids and failure sheets. Check: each of the 59 changed text files equals its committed version once the IDs are mapped back.
- 2026-12-02 — Built 1d (codeword map, versions 1–10, checked on V3-M, V5-Q, and V7-M against ZXing and WeChat, plus two negative controls) and 3c (measurement tool, exact counts on painted errors, matches the B0 maps). Ran 3d Step 0 as B0.6 on the frozen baseline. Final images use 5% (dev) and 14% (scenes) of the RS budget on average, and at most 46%. Every decoder failure is within the budget. Step 0 supports a go, with the gate metric paired with decoder SSR. The 100-prompt full run waits for the user's choice of prompts.
- 2026-12-02 — The user approved the 3d full run. Wrote 100 new prompts (`prompts_full.json`: 50 objects, 50 scenes) and `b0_full.json` (frozen baseline, seed 0). Fixed the gate reading before the result: over-correction holds if the mean final budget use is at most 50% in both splits, which reads the guide's "uses most of the RS budget" as more than half. Submitted job 938192 (`8gpus`, 1 GPU, 1 h). It exited with code 2 at argument parsing, before any image, because `generate.py` and `evaluate.py` hard-coded the split choices. Both now check the split against the config's `splits`. Resubmitted as job 938467.
- 2026-12-02 — Task 3d full run done (B0.7). Mean final RS-budget usage is 5% for objects and 12% for scenes, and 32% and 46% under the pessimistic `center_otsu` reader. Both pass the 50% rule, so the gate reads **go**. Stage 1 is over t for 41 of 100 images. 29 of 31 WeChat failures are within the budget. The `window` reader overcounted on 2 WeChat-read images because of its fixed 0.5 threshold, so D19's claim that it passed the check holds only on the B0 images.
