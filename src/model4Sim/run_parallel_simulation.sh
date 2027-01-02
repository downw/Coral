#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Sequential execution avoids loading three copies of Gemma on the same GPU.
for dataset in ML1m Steam Amazon; do
    python "$here/run_sim.py" --dataset "$dataset" "$@"
done
