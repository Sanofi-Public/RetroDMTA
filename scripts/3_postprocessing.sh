#!/usr/bin/env bash
set -euo pipefail

# Usage: ./scripts/postprocessing.sh [--suffix SUFFIX] DATASET [DATASET...]

SUFFIX=""
DATASETS=()

# — parse arguments —
while [[ $# -gt 0 ]]; do
  case "$1" in
    --suffix|-s)
      if [[ -n "${2:-}" ]]; then
        SUFFIX="$2"
        shift 2
      else
        echo "Error: --suffix requires an argument"
        exit 1
      fi
      ;;
    *)
      DATASETS+=("$1")
      shift
      ;;
  esac
done

if [[ ${#DATASETS[@]} -lt 1 ]]; then
  echo "Usage: $0 [--suffix SUFFIX] DATASET [DATASET...]"
  exit 1
fi

# — locate script and project root —
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
PROJECT_ROOT="$( dirname "${SCRIPT_DIR}" )"

# — which preprocessing scripts to run (relative to code/<DATASET>) —
declare -a SCRIPTS=(
  "2_1_exploitation.py"
  "2_2_exploration.py"
  "2_3_tmap.py"
)

# — loop over every dataset you passed in —
for DATASET in "${DATASETS[@]}"; do
  if [[ -n "${SUFFIX}" ]]; then
    echo "🔄  Postprocessing of '${DATASET}' with suffix '${SUFFIX}'"
  else
    echo "🔄  Postprocessing of '${DATASET}'"
  fi

  CODE_DIR="${PROJECT_ROOT}/code/${DATASET}"

  if [[ ! -d "${CODE_DIR}" ]]; then
    echo "❌  Skipping '${DATASET}': code directory not found at '${CODE_DIR}'"
    continue
  fi

  for script in "${SCRIPTS[@]}"; do
    # pick the right env
    if [[ "$script" == "2_3_tmap.py" ]]; then
      ENV_NAME="RetroDMTA_TMAP"
    else
      ENV_NAME="RetroDMTA"
    fi
    eval "$(conda shell.bash hook)"
    conda activate "${ENV_NAME}"
    cd "${CODE_DIR}"
    if [[ -n "${SUFFIX}" ]]; then
      python3 "${script}" --suffix "${SUFFIX}"
    else
      python3 "${script}"
    fi
  done

done

cat << EOF

🎉  Done! You've postprocessed: ${DATASETS[*]}

EOF