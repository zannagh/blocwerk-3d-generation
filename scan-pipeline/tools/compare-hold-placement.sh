#!/bin/sh
# Hold placement against the marker placement on a real scan, from the raw scan package.
#
#   tools/compare-hold-placement.sh <scan package> <model.json> <holds .csv or .json> <out dir> <result dir>
#
# Runs keyframes, sfm, poses, dense, surface and `place` by markers into <out dir> (COLMAP on the GPU host over ssh,
# like the original runs: --gpu-host; the GPU host's job folders under C:\scan-work are removed after each stage), then
# compares rigid ICP, sized ICP and hold placement against the marker placement into <result dir> (compare.json,
# table.md). Stages already finished in <out dir> are skipped, so a cut run goes on. Run from scan-pipeline/ with
# its venv.
set -eu
[ $# -eq 5 ] || { sed -n '2,10p' "$0"; exit 2; }
package=$1 model=$2 holds=$3 out=$4 result=$5
py=venv/bin/python
case "$holds" in
  *.csv) mkdir -p "$out"; $py -m scanpipe.evaluation.holds_export "$holds" "$out/known-holds.json"; holds=$out/known-holds.json ;;
esac
for stage in keyframes sfm poses dense surface place; do
  if [ -f "$out/.done/$stage.json" ]; then echo "[$stage] done earlier"; continue; fi
  venv/bin/scan-process "$package" --out "$out" --gpu-host --wall-model "$model" --place-by-markers --only "$stage"
done
$py -m scanpipe.evaluation.placement_compare --out "$out" --package "$package" --model "$model" --holds "$holds" \
  --result "$result"
