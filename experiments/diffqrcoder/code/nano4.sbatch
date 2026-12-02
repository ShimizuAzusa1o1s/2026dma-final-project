#!/usr/bin/env bash
# Run one recipe of code/run.sh as a Slurm job on nano4 (one H200).
#
# Usage, from experiments/diffqrcoder/ on the login node:
#   sbatch --time 0:30:00 code/nano4.sbatch b0 code/configs/b0_smoke.json
#   sbatch --time 1:00:00 code/nano4.sbatch b0 code/configs/b0_baseline.json
#
# The job runs offline, so run code/prefetch.sh on the login node first.
# Each H200 allows at most 12 CPU cores and 200 GB of host memory.
#SBATCH --job-name=diffqrcoder-b0
#SBATCH --account=ACD115240
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#SBATCH --output=/work/b12705048/diffqrcoder/logs/slurm-%x-%j.out
set -euo pipefail

# sbatch copies this file, so the job starts in the submit folder, the repository root.
cd "$SLURM_SUBMIT_DIR"
source code/env.sh

# The manual forbids data in /tmp on any node.
export TMPDIR="$WORK/tmp/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
# Every weight file is already in the caches under $WORK.
export HF_HUB_OFFLINE=1

commit="$(git rev-parse --short HEAD)"
echo "job $SLURM_JOB_ID on $(hostname), commit $commit, recipe: $*"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
status=0
code/run.sh "$@" || status=$?
rm -rf "${TMPDIR:?}"
# A waiter reads this line from the log, so it never has to poll the scheduler.
echo "job $SLURM_JOB_ID finished: exit $status"
exit "$status"
