#!/usr/bin/env bash
# One case per process, optionally one case per Slurm array task.
set -euo pipefail
cases=(C01 C02 C03 C04 C05 C06 C08 C09 C10 C11 C12 C13 C14 C15 C16 C17)
if [[ -n ${SLURM_ARRAY_TASK_ID:-} ]]; then
    cd "$SLURM_SUBMIT_DIR"
    cases=("${cases[$SLURM_ARRAY_TASK_ID]}")
else
    cd "$(dirname "$0")/.."
fi
for id in "${cases[@]}"; do
    if [[ ${1:-} == download ]]; then
        python experiments/study.py "$id" download
    else
        python experiments/study.py "$id" calibrate --output "${1:-runs/paper}"
        python experiments/study.py "$id" reuse --output "${1:-runs/paper}"
    fi
done
