#!/bin/bash
set -e

export RANK="${PMI_RANK:-${PALS_RANKID:-}}"
export WORLD_SIZE="${PMI_SIZE:-${PALS_SIZE:-$NUM_XPUS}}"
export LOCAL_RANK="${MPI_LOCALRANKID:-${PMI_LOCAL_RANK:-${PALS_LOCAL_RANKID:-}}}"
export LOCAL_WORLD_SIZE="${MPI_LOCALNRANKS:-${PALS_LOCAL_SIZE:-$NUM_XPUS}}"
if [ -z "$RANK" ] || [ -z "$LOCAL_RANK" ]; then
  echo "MPI launcher did not supply rank or local rank" >&2
  exit 1
fi
exec "$@"
