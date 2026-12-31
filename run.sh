#!/usr/bin/env bash
# On the rented machine, after the shared setup. run.sh data DATASET WHICH | targets DATASET WHICH | train CELL | eval CELL...
set -uo pipefail
cd "$(dirname "$0")"; export PATH="$HOME/.local/bin:$PATH" HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 WANDB_MODE=disabled OPENPI=$HOME/openpi TOKENIZERS_PARALLELISM=false
PI=$OPENPI/.venv/bin/python; export SIM_PYTHON=$HOME/robots-env/bin/python JAX_COMPILATION_CACHE_DIR=$HOME/.cache/jax ROBOTS_RUNS=${ROBOTS_RUNS:-$HOME/jepa_runs}
case "${1:?data, targets, train or eval}" in
data) $SIM_PYTHON -m robots.data $2 ;;
targets) $HOME/speech/bin/python -m robots.jepa $2 $3 ;;
train) for t in 1 2 3; do XLA_PYTHON_CLIENT_MEM_FRACTION=${GB:-0.60} $PI -m robots.pi $2 && exit 0; echo "$2 stopped, try $t"; done; exit 1 ;;
eval) shift; XLA_PYTHON_CLIENT_MEM_FRACTION=${GB:-0.21} SIM_WORKERS=${SIM_WORKERS:-3} $PI -m robots.evaluate pi "$@" ;;
esac
