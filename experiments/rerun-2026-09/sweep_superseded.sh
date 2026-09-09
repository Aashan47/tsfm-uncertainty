#!/bin/bash
# Sweep the workspace for superseded Paper 3 claims.
# Rewritten 2026-09-09 after a review found the previous version silently useless:
#   (1) it used RELATIVE paths, so running it from its own directory printed "(no occurrences)"
#       for every pattern, a false all-clear;
#   (2) its "marked" test looked only +/-70 chars around the FIRST hit, so a section-level
#       retraction banner a few lines above read as UNMARKED, and later unmarked hits in the same
#       file were never examined;
#   (3) its patterns were frozen at round 7 and covered none of the later changes.
# It now resolves its own repo root, checks each hit against the 40 lines above it, and reports
# every hit rather than the first.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$ROOT" || exit 1
SCOPE=(papers/paper3-tsfm-uncertainty RESEARCH-CONTEXT)
# Anything here is a claim the paper no longer makes. Add a line whenever a number changes.
PATTERNS=(
  "47.8" "64.5" "51.4"                        # pre-correction online headline
  "79.2"                                      # leaky ACI, only valid as a labelled contrast
  "82 -> 50" "69.3%"                          # N=50 multimodel
  "-2.4 / -7.0 / -13.3"                       # N=20 leakage
  "deployable fix" "cannot see the shift"     # retracted mechanism / framing
  "share the T5 backbone and pretraining corpus"
  "two of the four diagnosis datasets" "two of four datasets" "two of the four datasets"
                                              # contamination miscount (it is three of four)
  "+2.9 points" "24 online paired intervals"  # superseded bound / uncomputed Bonferroni
  "three deployable" "three CQR variants"     # pre-weighted-arm counts
  "middle bins"                               # pre-correction oracle framing
  "[+2.3,+12.2]" "[+2.3, +12.2]" "[+2.4,+7.4]" "[+2.4, +7.4]"                # CIs before the arm / before the RNG fix
  "[+2.2,+12.2]" "[+2.2, +12.2]"                                              # ACI-vs-native CI before the per-arm-RNG repair
  "smallest size released" "smallest-size Chronos"                            # false: small is 3rd of 4 (Bolt) / 3rd of 5 (T5)
  "dataset-keyed grouping" "wrapper we did not test"                          # wrong inference: every arm is already dataset-local
  "four of five" "Nine of twenty" "Nine of these twenty"                      # miscounts: five of five, eleven detectable
  "restore the marginal rate by loss" "giving up coverage in every other bin" # sign reversed: native OVER-covers bins 1-4
  "redistributes coverage" "moves coverage rather than adding"                # ACI is wider than native in every bin
  ">50% score inflation" "43% MAE"                                            # magnitudes NOT in arXiv 2510.13654 (position paper)
  "[+2.5,+12.4]" "[+2.5, +12.4]" "[+2.4,+7.5]" "[+2.4, +7.5]"                 # CIs before series-level clustering
  "[+1.2,+9.4]" "[+1.2, +9.4]" "[-4.2,+3.9]" "[-4.2, +3.9]"                   # ditto, adjusted and nonexch
  "deployable wrapper" "deployable post-hoc" "four deployable" "five deployable"
  "both deployable"                                                            # the round-11 rename to "fixed-rule"
  "57 contributing" "57 distinct streams" "57 streams"                          # test entries counted as independent units
  "1.03/1.09/1.17/0.99" "0.71x native" "at equal width"                        # widths pooled across a 93,000x scale gap
  "four static and one sequential" "four deployable"                            # wrapper counts before the persistence arm
  "24 online paired intervals" "24 online intervals"
  "twenty cells are below" "twenty-five cells" "all three detectably"
  "[75.6,83.9]"                               # stale oracle CI
  "chronos-2 unavailable"
)
EXCLUDE='superseded/|\.pre-rerun-backup|sweep_superseded\.sh|\.venv-p3/|site-packages/'
# Known-legitimate occurrences, matched on the SURROUNDING TEXT, never on line numbers: an earlier
# version keyed on line numbers and went stale the moment the file was edited, which is exactly the
# failure this script exists to catch.
allowed() {  # $1=file $2=line $3=pattern
  local ctx start end
  start=$(( $2 > 2 ? $2 - 2 : 1 )); end=$(( $2 + 2 ))
  ctx=$(sed -n "${start},${end}p" "$1" | tr '\n' ' ')
  case "$ctx" in
    *"81.3/79.2/78.6/86.4"*)              return 0 ;;  # per-dataset coverage, not the leaky ACI figure
    *"the unlagged version reports"*)     return 0 ;;  # labelled leaky contrast, reported on purpose
    *"an unlagged implementation reports"*) return 0 ;;  # same, in the checklist
    *"is only half right"*)               return 0 ;;  # names the explanation it rejects
    *"raised native's extreme-bin coverage from"*) return 0 ;;  # the re-stratification disclosure
    *"chronos-2 unavailable"*)
      # the PARENT scripts in experiments/ are the untouched July originals, kept so the ports are
      # auditable by diff; only the rerun-2026-09 copies are current.
      case "$1" in */rerun-2026-09/*) return 1 ;; *) return 0 ;; esac ;;
  esac
  return 1
}

# --audit: report which patterns match nothing anywhere. A guard that matches nothing is USUALLY
# success (the retracted value is gone), but it is also what a mistyped pattern looks like, and a
# mistyped pattern gave this sweep three false all-clears in a row. Whenever you ADD a pattern to
# catch a value you can see in the workspace, run --audit and confirm it is NOT listed as dead
# before you trust a clean exit.
if [ "${1:-}" = "--audit" ]; then
  echo "pattern audit: patterns matching nothing outside this script"
  dead=0
  for pat in "${PATTERNS[@]}"; do
    n=$(grep -rlF -e "$pat" "${SCOPE[@]}" \
          --include="*.md" --include="*.tex" --include="*.py" \
          --include="*.bib" --include="*.sh" 2>/dev/null \
        | grep -v "sweep_superseded.sh" | grep -vE "$EXCLUDE" | wc -l | tr -d ' ')
    if [ "$n" = "0" ]; then echo "  DEAD: $pat"; dead=$((dead+1)); fi
  done
  echo "$dead of ${#PATTERNS[@]} patterns are dead."
  exit 0
fi

status=0
for pat in "${PATTERNS[@]}"; do
  hits=""
  while IFS= read -r f; do
    [[ "$f" =~ $EXCLUDE ]] && continue
    # a file may declare itself a historical record in its first 12 lines
    head -12 "$f" 2>/dev/null | grep -q "SWEEP-EXEMPT" && continue
    # a file may also mark a point below which everything is a historical record
    cut=$(grep -n "SWEEP-EXEMPT-BELOW" "$f" 2>/dev/null | head -1 | cut -d: -f1)
    while IFS=: read -r ln _; do
      # window ENDS at ln-1: a line may never clear itself, which was the previous bug.
      # A hit clears only if RETRACTED-VALUE appears in the 40 lines ABOVE it, or on the hit line
      # itself. Same-line markers are how the two inventory tables are written; they were
      # previously clearing only by accident, via a neighbouring row's token.
      MARK='^[[:space:]>*_#-]*RETRACTED-VALUE'
      if sed -n "${ln}p" "$f" | grep -qE "$MARK"; then
        continue
      fi
      if [ "$ln" -gt 1 ]; then
        start=$(( ln > 40 ? ln - 40 : 1 )); prev=$(( ln - 1 ))
        if sed -n "${start},${prev}p" "$f" | grep -qE "$MARK"; then
          continue
        fi
      fi
      [ -n "${cut:-}" ] && [ "$ln" -gt "$cut" ] && continue
      allowed "$f" "$ln" "$pat" && continue
      hits+="      $f:$ln"$'\n'
      status=1
    done < <(grep -niF -e "$pat" "$f" 2>/dev/null)
  # Scope is CLAIMS, not evidence. Prose (.md/.tex), shipped source (.bib), and executable
  # description (.py/.sh) can assert a superseded value; a dated .log or a results .json is the
  # primary record of the run that produced it and MUST still contain its own numbers, so those
  # are deliberately out of scope. Scanning them floods the sweep and trains you to ignore it.
  done < <(grep -rlF -e "$pat" "${SCOPE[@]}" \
             --include="*.md" --include="*.tex" --include="*.py" \
             --include="*.bib" --include="*.sh" 2>/dev/null)
  if [ -n "$hits" ]; then
    echo "UNMARKED occurrences of: $pat"
    printf '%s' "$hits"
  fi
done
[ $status -eq 0 ] && echo "sweep clean: every occurrence is inside a retraction/supersession marker or an excluded archive"
exit $status
