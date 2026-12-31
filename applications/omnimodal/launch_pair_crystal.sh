#!/bin/bash
set -eo pipefail
exec bash "$(dirname "$0")/submit_pair_workflow.sh" crystal
