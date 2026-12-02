#!/bin/bash
# Build an isolated output tree conv/<gt_convention>/ : code and data are symlinks to the repository, the output
# directories (results/, tables/, figures/, paper_figures/, audit/) are real copies, so every script (which derives its
# root from its own path) writes there and the main outputs (soft_positive) are untouched.
# The rows and rank files of the datasets that are identical under all conventions (Corridor, ESSEX3IN1, Pitts30k) are
# carried over; those of GardensPoint, StLucia, SFU are left out and recomputed under the convention.
set -e
CONV=$1; REPO=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd); T=$REPO/conv/$CONV
rm -rf $T; mkdir -p $T/results/ranks $T/results/runs_parts $T/logs $T/audit
for d in scripts nvsvpr configs datasets evaluation feature_extraction features images manifests Generatedviews Generatedviews_viewcrafter weights extern genwarp_script; do ln -s $REPO/$d $T/$d; done
cp -r $REPO/tables $REPO/figures $REPO/paper_figures $T/
find $REPO/results -maxdepth 1 -type f ! -name runs.csv -exec cp {} $T/results/ \;
grep -v -E '^(GardensPoint|StLucia|SFU),' $REPO/results/runs.csv > $T/results/runs.csv
( cd $REPO/results/ranks && for f in Corridor__* ESSEX3IN1__* Pitts30k__*; do ln -s $REPO/results/ranks/$f $T/results/ranks/$f; done )
cp $REPO/audit/*.csv $REPO/audit/*.md $REPO/audit/kappa.py $T/audit/ 2>/dev/null || true
echo "$CONV" > $T/GT_CONVENTION.txt
echo "tree $T: $(wc -l < $T/results/runs.csv) run rows carried over, $(ls $T/results/ranks | wc -l) rank files linked"
