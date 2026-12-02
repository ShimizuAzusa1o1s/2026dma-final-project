# Aesthetic QR-Code Final Project

This private repository holds the team's code and experiments for the aesthetic QR-code final project.
The research question asks whether an RS-budget reward can steer a frozen diffusion model to more aesthetic QR codes than DiffQRCoder at the same scan success rate.

## Layout

| Path | Content |
|---|---|
| `experiments/diffqrcoder/` | DiffQRCoder baseline (B0): the released code with its history, plus our runner, configs, and results |

## Experiments

- `experiments/diffqrcoder/docs/plan.md` holds the B0 plan, the decisions, and the progress log.
- `experiments/diffqrcoder/docs/experiment.md` holds one section per experiment, with its results.
- Each run's metrics, scores, and review grids are in `experiments/diffqrcoder/results/<run>/`.

To run a B0 recipe on nano4, start from `experiments/diffqrcoder/` and follow the usage lines at the top of `code/run.sh` and `code/nano4.sbatch`.
