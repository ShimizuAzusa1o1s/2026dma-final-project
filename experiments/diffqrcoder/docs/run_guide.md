# Run Guide: DiffQRCoder Baseline (task 3a)

This page shows how to generate and score B0 baseline images on your own GPU with the frozen config.
Frozen tag: `b0-frozen-2026-12-02`. Primary config: `code/configs/b0_baseline.json` (decision D17 in `docs/plan.md`).
Run every command from `experiments/diffqrcoder/`, because the configs use paths relative to it.

## Requirements and cost

| Item | Need |
|---|---|
| GPU | NVIDIA with CUDA 12 and at least 16 GB VRAM; the run peaks at 14.4 GB |
| Disk | about 15 GB: environment 5.5 GB, weights 8 GB, 1.5 MB per example |
| Software | Linux, Python 3.10 through `uv`, `curl`, `git` |

Measured on one H200, one example takes 1.8 s for stage 1 and 9.0 s for stage 2, or 11.1 s with SR-MPGD (`b0_baseline_mpgd20.json`).
Each run also spends about 3 min on model loading and scoring. A consumer GPU is slower, and no one has measured it yet. Add your numbers to this table.
A GPU with less than 16 GB is untested.

## 1. Set up once

1. Choose a folder for large files, and export it. Without it, `code/env.sh` uses `~/b0-work`.
   ```bash
   export B0_WORK=/data/b0-work    # any disk with 15 GB free
   ```
2. Create the environment:
   ```bash
   uv venv "$B0_WORK/.venv" --python 3.10
   uv pip install --python "$B0_WORK/.venv/bin/python" -r code/requirements_b0.txt
   ```
   The file pins the upstream versions (torch 2.6.0, diffusers 0.32.2). It adds `opencv-contrib-python` for the WeChat decoder, plus `zxing-cpp` and `open_clip_torch`.
   To use an environment you already have, set `B0_VENV` to its folder.
3. Download the weights: `code/prefetch.sh`. A second run skips files that are present.

Set `B0_WORK` (and `B0_VENV`, if you use it) in every new shell, for example in `~/.bashrc`.

## 2. Run

Copy the frozen config, and change only `run`, `prompts`, `splits`, `seeds`, and `limit`:

```bash
cp code/configs/b0_baseline.json code/configs/my_run.json
# Edit run, prompts, seeds. Prompt files look like code/configs/prompts_b0.json.
code/run.sh b0 code/configs/my_run.json
```

- The `b0` recipe generates, scores, and collects images. `code/run.sh` lists the separate steps.
- To try one example first, set `"limit": 1` in the copy.
- To pick a GPU, set `CUDA_VISIBLE_DEVICES`. One run uses one GPU, so run several configs in parallel on several GPUs.
- Use a run name with dashes, such as `my-run`, because it names the folder `results/<run>/`.

## 3. Read the outputs

| Path | Content |
|---|---|
| `results/<run>/<split>.metrics.json` | means of SSR (ZXing, WeChat), module error rates, CLIP-aes, CLIP score, time, VRAM |
| `results/<run>/<split>.scores.jsonl` | one row per example; `score` is final ZXing SSR |
| `results/<run>/<split>.grid.jpg` | stage 1 next to final, one row per example |
| `results/<run>/images/<split>/` | PNG copies, ignored by git |
| `$B0_WORK/outputs/<run>/<split>/<id>_modules.npz` | 29 × 29 maps for task 3c: `stage1` and `final` gray means per module, `target` bits, `data_mask` |

Read a module as dark or light by its mean against 0.5. The mean covers the central window of the module, as in SRL's `RegionMeanFilter`.
`code/run.sh fail-b0 <config>` draws the failure sheets. It needs no GPU.

## Known issues

- **λ₁ is 150, not the paper's 500.** With 500, the released SRL ruins about half the images (B0.1a).
- **λ₂ has no effect,** because the released perceptual loss is detached. See `docs/code_map.md`.
- **Stage 2 is not deterministic.** The same config and seed can differ by up to 222 gray levels between runs. Run-level metrics move by at most 0.11 SSR and 0.14 CLIP-aes.
- **`easynegative` is plain text.** No embedding is loaded, as in the released code.

## Appendix: nano4 (Slurm)

On nano4, `code/env.sh` defaults to `/work/$USER/diffqrcoder`. The login node has no GPU, so submit each run as a job:

```bash
sbatch -A <account> -p 8gpus --time 1:00:00 code/nano4.sbatch b0 code/configs/my_run.json
```

- Run `code/prefetch.sh` on the login node first, because jobs run offline.
- Edit the `#SBATCH --output` path in `code/nano4.sbatch` to your own `/work` folder.
- Wait by reading the log's last line, `job <id> finished: exit <status>`, and do not poll `squeue`.
- Do not edit `code/` while a job is queued or running, because the job reads the scripts when it starts them.
