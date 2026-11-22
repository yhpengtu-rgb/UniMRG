#!/usr/bin/env bash
set -e
source "$(dirname "$0")/env.sh"

python -m UniDraft.check \
  --target-checkpoint "$UNIDRAFT_TARGET" --draft-checkpoint "$UNIDRAFT_DRAFT" \
  --output-dir "$UNIDRAFT_RUN_DIR/structure"
