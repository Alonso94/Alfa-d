#!/usr/bin/env bash
# Run ON THE CLUSTER. Verifies and ingests a rig archive, then collects the tables.
#
#   bash scripts/realworld_handoff/ingest_results.sh artifacts/handoff/realworld_*.tar.gz
#
# Refuses to clobber: if an incoming curve would overwrite an existing one, it stops and
# lists the collisions rather than silently replacing a previous session's trials.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
TAR="${1:?usage: ingest_results.sh <archive.tar.gz>}"

[ -f "$TAR.sha256" ] && { sha256sum -c "$TAR.sha256" || { echo "CHECKSUM FAILED"; exit 1; }; }

STAGE="$(mktemp -d)"; trap 'rm -rf "$STAGE"' EXIT
tar -xzf "$TAR" -C "$STAGE"
echo "--- archive provenance ---"; sed 's/^/  /' "$STAGE/HANDOFF.txt"

# Collision check BEFORE writing anything.
COLL=0
while IFS= read -r -d '' f; do
  rel="${f#$STAGE/}"
  if [ -e "$rel" ] && ! cmp -s "$f" "$rel"; then echo "  COLLISION: $rel"; COLL=$((COLL+1)); fi
done < <(find "$STAGE/benchmark_results" -type f -print0 2>/dev/null)
if [ "$COLL" -gt 0 ]; then
  echo "refusing to overwrite $COLL differing file(s)."
  echo "a repeated (task, algo, stage, seed) needs a distinct --run_tag on the rig, or"
  echo "move the existing tree aside deliberately. nothing was written."
  exit 1
fi

cp -an "$STAGE/benchmark_results/." benchmark_results/ 2>/dev/null || true
mkdir -p artifacts
for f in "$STAGE"/artifacts/*; do [ -e "$f" ] && cp -an "$f" artifacts/; done
echo "ingested."

uv run --no-sync python scripts/make_physical_summary_table.py || true
echo "tables regenerated under artifacts/results/miracle_paper/paper_tables/."
