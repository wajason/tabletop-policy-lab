#!/usr/bin/env bash
# Everything that needs an RTX GPU, one stage per command (reproduce.py calls these).
#
#   bash rtx/run.sh setup                                        install and test the cameras (once per machine)
#   bash rtx/run.sh <record|record_parallel|eval> ...            one stage (arguments: see rtx/<stage>.sh)
#   bash rtx/run.sh status                                       results so far
#
# Every stage can be run again after an interruption. Results are in outputs/rtx/, datasets in datasets/local/.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$REPO"
case ${1:-help} in
  setup) bash rtx/setup.sh;;
  record|record_parallel|eval) s=$1; shift; bash "rtx/$s.sh" "$@";;
  status) cat "$OUT/results.tsv" 2>/dev/null; tail -5 "$OUT/rtx.log" 2>/dev/null;;
  *) sed -n 2,9p "$0";;
esac
