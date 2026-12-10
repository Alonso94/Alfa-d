#!/usr/bin/env bash
# Run ON THE RIG PC after a session. Packs exactly the hardware results into one
# verifiable archive. Read-only with respect to the robot: it copies files, nothing else.
#
#   bash scripts/realworld_handoff/pack_results.sh [session_label]
#
# Produces  artifacts/handoff/realworld_<label>_<UTC>.tar.gz  + a .sha256 next to it.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

LABEL="${1:-session}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="artifacts/handoff"; mkdir -p "$OUT"
STAGE="$(mktemp -d)"; trap 'rm -rf "$STAGE"' EXIT

# Only the real_world tree. Sim results never leave the cluster, and shipping them back
# would risk overwriting authoritative cluster runs on ingest.
if [ -d benchmark_results/real_world ]; then
  mkdir -p "$STAGE/benchmark_results"
  cp -a benchmark_results/real_world "$STAGE/benchmark_results/"
fi
mkdir -p "$STAGE/artifacts"
for f in artifacts/reset_manifest.json; do
  [ -f "$f" ] && cp -a "$f" "$STAGE/artifacts/"
done

# Provenance the tables need and that cannot be reconstructed later.
{
  echo "label: $LABEL"
  echo "packed_utc: $STAMP"
  echo "alfa_d_commit: $(git rev-parse HEAD)"
  echo "alfa_d_dirty: $(test -n "$(git status --porcelain)" && echo true || echo false)"
  echo "miracle_version: $(uv run --no-sync python -c 'import miracle;print(getattr(miracle,\"__version__\",\"unknown\"))' 2>/dev/null || echo unknown)"
} > "$STAGE/HANDOFF.txt"

# Inventory: curve count, and how many runs are flagged as genuine hardware. A mock run
# (no --arm) is indistinguishable by filename, so the count is what catches it.
uv run --no-sync python - "$STAGE" <<'PY' >> "$STAGE/HANDOFF.txt"
import json, sys
from pathlib import Path
root = Path(sys.argv[1]) / "benchmark_results" / "real_world"
n = hw = 0
for p in root.rglob("*.npy"):
    n += 1
    m = p.with_suffix("").with_suffix(".metadata.json")
    meta = json.loads(m.read_text()) if m.exists() else {}
    hw += bool((meta.get("hardware") or {}).get("is_hardware"))
print(f"curves_total: {n}")
print(f"curves_hardware: {hw}")
print(f"curves_mock_or_unflagged: {n - hw}")
PY

TAR="$OUT/realworld_${LABEL}_${STAMP}.tar.gz"
tar -czf "$TAR" -C "$STAGE" .
sha256sum "$TAR" > "$TAR.sha256"
echo "wrote $TAR"
cat "$STAGE/HANDOFF.txt" | sed 's/^/  /'
