#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" TOKENIZERS_PARALLELISM=false
case "${1:?Usage: run.sh collect|train|test|speed|score [options]}" in
  score) module="UniDraft.$1"; shift ;;
  *) module=UniDraft.cli ;;
esac
exec "${UNIDRAFT_PYTHON:-python}" -m "$module" "$@"
