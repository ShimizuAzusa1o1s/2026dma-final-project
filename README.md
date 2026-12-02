# Aesthetic QR-Code Final Project

This private repository holds the team's code and experiments for the aesthetic QR-code final project.
The research question asks whether an RS-budget reward can steer a frozen diffusion model to more aesthetic QR codes than DiffQRCoder at the same scan success rate.

## Layout

| Path | Content |
|---|---|
| `experiments/diffqrcoder/` | DiffQRCoder baseline (B0): the released code with its history, plus our runner, configs, and results |
| `tools/qr-codeword-map/` | codeword-to-module map of a QR symbol, with figures (task 1d) |
| `tools/qr-measure/` | module grid, codeword errors and RS-budget usage per block, and decoding with ZXing and WeChat (task 3c) |

## Experiments

- `experiments/diffqrcoder/docs/plan.md` holds the B0 plan, the decisions, and the progress log.
- `experiments/diffqrcoder/docs/experiment.md` holds one section per experiment, with its results.
- Each run's metrics, scores, and review grids are in `experiments/diffqrcoder/results/<run>/`.
- `experiments/diffqrcoder/docs/run_guide.md` shows how to run the baseline on your own GPU (task 3a).
- `experiments/diffqrcoder/docs/code_map.md` maps the released code to the paper (task 3b).

## Naming

File names use underscores, such as `run_guide.md`. Folder names use dashes, such as `results/b0-srg150/`.
