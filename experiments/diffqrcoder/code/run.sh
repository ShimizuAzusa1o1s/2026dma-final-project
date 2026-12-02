#!/usr/bin/env bash
# Run one named B0 recipe. On a personal GPU, run it directly. On nano4,
# submit it through code/nano4.sbatch, because the login node has no GPU.
#
# Usage, from experiments/diffqrcoder/:
#   code/run.sh infer-b0 <config>...    generate images for every split in each config
#   code/run.sh eval-b0 <config>...     score those images into results/<run>/
#   code/run.sh collect-b0 <config>...  copy the images into results/<run>/images/
#                                       and draw one review grid per split
#   code/run.sh b0 <config>...          all three steps, one config after another
#   code/run.sh fail-b0 <config>...     B0.5 failure analysis on the saved module
#                                       maps (no GPU, so the login node may run it)
#   code/run.sh budget-b0 <config>...   task 3d Step 0: RS-budget usage per image
#                                       with tools/qr-measure (no GPU)
set -euo pipefail

source code/env.sh
# generate.py imports the diffqrcoder package from the repository root
export PYTHONPATH="$PWD:$PWD/code"
python="$VENV/bin/python"

# config_value <config> <key>: print one top-level field of a JSON config
config_value() {
    "$python" -c "import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])" \
        "$1" "$2"
}

# config_splits <config>: print the config's splits, one per line
config_splits() {
    "$python" -c "import json, sys; print(*json.load(open(sys.argv[1]))['splits'])" \
        "$1" | tr ' ' '\n'
}

infer_b0() {
    local config="$1" run split
    run="$(config_value "$config" run)"
    for split in $(config_splits "$config"); do
        echo "infer-b0: $run, $split"
        "$python" code/generate.py \
            --config "$config" \
            --split "$split" \
            --output-dir "$OUTPUTS/$run"
    done
}

eval_b0() {
    local config="$1" run split
    run="$(config_value "$config" run)"
    for split in $(config_splits "$config"); do
        echo "eval-b0: $run, $split"
        "$python" code/evaluate.py \
            --config "$config" \
            --split "$split" \
            --output-dir "$OUTPUTS/$run" \
            --results-dir "results/$run" \
            --models-dir "$MODELS"
    done
}

collect_b0() {
    local config="$1" run
    run="$(config_value "$config" run)"
    "$python" code/collect.py \
        --config "$config" \
        --output-dir "$OUTPUTS/$run" \
        --results-dir "results/$run"
}

fail_b0() {
    local config="$1" run
    run="$(config_value "$config" run)"
    "$python" code/failures.py \
        --config "$config" \
        --output-dir "$OUTPUTS/$run" \
        --results-dir "results/$run"
}

budget_b0() {
    local config="$1" run
    run="$(config_value "$config" run)"
    "$python" code/budget.py \
        --config "$config" \
        --output-dir "$OUTPUTS/$run" \
        --results-dir "results/$run"
}

recipe="${1:?usage: code/run.sh <recipe> <config>...}"
shift
if [[ $# -eq 0 ]]; then
    echo "usage: code/run.sh <recipe> <config>..." >&2
    exit 2
fi
for config in "$@"; do
    case "$recipe" in
        infer-b0)
            infer_b0 "$config"
            ;;
        eval-b0)
            eval_b0 "$config"
            ;;
        collect-b0)
            collect_b0 "$config"
            ;;
        fail-b0)
            fail_b0 "$config"
            ;;
        budget-b0)
            budget_b0 "$config"
            ;;
        b0)
            infer_b0 "$config"
            eval_b0 "$config"
            collect_b0 "$config"
            ;;
        *)
            echo "unknown recipe: $recipe" >&2
            exit 2
            ;;
    esac
done
