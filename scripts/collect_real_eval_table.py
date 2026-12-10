#!/usr/bin/env python
"""Render real-robot checkpoint evaluations from the canonical result tree.

Each evaluation is read from its ``.npy`` curve and ``.metadata.json`` sidecar
under ``benchmark_results/real_world/single/realrobot``. Only runs carrying
real-hardware provenance and an ``eval_*`` run tag are included. Runs whose
recorded source-checkpoint hash disagrees with the manifest that lists that
checkpoint are skipped.

Both handoff sets are consulted: ``checkpoints/handoff`` (attractor control, the
main-paper campaign) and ``checkpoints/handover_position`` (position control, the
appendix campaign). A checkpoint listed in neither is *reported* as unverified and
still included -- dropping data at the rig would be worse than hiding it -- so read
the stderr warnings before trusting a table.

    uv run python scripts/collect_real_eval_table.py
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
DEFAULT_REAL_DIR = REPO / "benchmark_results/real_world/single/realrobot"
DEFAULT_HANDOFF_MANIFEST = REPO / "checkpoints/handoff/MANIFEST.json"
POSITION_HANDOFF_MANIFEST = REPO / "checkpoints/handover_position/MANIFEST.json"
# Both regimes are evaluated in one campaign. Checkpoint filenames differ between the
# two sets (``_Demo_``/``_jitter_`` vs ``_posA_``/``_posB_``), so a union of the two
# manifests cannot collide, and consulting only one would leave the other regime's runs
# unverified rather than skipped -- silently, which is the failure worth avoiding.
DEFAULT_MANIFESTS = (DEFAULT_HANDOFF_MANIFEST, POSITION_HANDOFF_MANIFEST)


def _handoff_hashes(paths):
    """file name -> sha256, unioned over every manifest that exists."""
    if paths is None:
        return {}
    if isinstance(paths, (str, Path)):
        paths = [paths]
    hashes = {}
    for path in paths:
        path = Path(path)
        if not path.exists():
            continue
        manifest = json.loads(path.read_text())
        for entry in manifest.get("checkpoints", []):
            hashes[entry["file"]] = entry["sha256"]
    return hashes


def _load_final_success(path):
    curve = np.load(path, allow_pickle=False)
    if curve.ndim != 2 or curve.shape[1] < 2:
        raise ValueError(f"expected an [N,2] result array, got {curve.shape}")
    finite = np.isfinite(curve[:, 0]) & np.isfinite(curve[:, 1])
    curve = curve[finite]
    if not len(curve):
        raise ValueError("result curve contains no finite evaluation points")
    return float(curve[np.argsort(curve[:, 0])[-1], 1])


def load_real_evaluations(real_dir=DEFAULT_REAL_DIR,
                          handoff_manifest=DEFAULT_MANIFESTS,
                          include_mock=False, warn=True):
    """Return one row per saved ``eval_*`` seed from the real-world tree."""
    real_dir = Path(real_dir)
    handoff_hashes = _handoff_hashes(handoff_manifest)
    rows = []
    skipped = []
    unverified = []
    seen = {}

    if not real_dir.exists():
        return rows

    for result_path in sorted(real_dir.rglob("*.npy")):
        metadata_path = result_path.with_suffix(".metadata.json")
        if not metadata_path.exists():
            continue
        try:
            metadata = json.loads(metadata_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            skipped.append((result_path, f"invalid metadata: {exc}"))
            continue

        run_tag = metadata.get("run_tag") or ""
        if not run_tag.startswith("eval_"):
            continue
        if not include_mock and not (metadata.get("hardware") or {}).get("is_hardware"):
            skipped.append((result_path, "not a hardware run"))
            continue

        transfer = metadata.get("transfer") or {}
        checkpoint = transfer.get("load_policy")
        checkpoint_name = Path(checkpoint).name if checkpoint else None
        expected_hash = handoff_hashes.get(checkpoint_name)
        if expected_hash is None:
            # Listed in no manifest: provenance cannot be established. Kept, but loud.
            unverified.append((result_path, checkpoint_name))
        elif transfer.get("source_checkpoint_sha256") != expected_hash:
            skipped.append((result_path, f"stale handoff checkpoint: {checkpoint_name}"))
            continue

        relative = result_path.relative_to(real_dir)
        parts = relative.parts
        if len(parts) < 6:
            skipped.append((result_path, "unexpected result-tree layout"))
            continue
        try:
            success = _load_final_success(result_path)
            seed = int(metadata.get("seed", result_path.stem))
        except (OSError, TypeError, ValueError) as exc:
            skipped.append((result_path, str(exc)))
            continue

        row = {
            "task": metadata.get("task") or parts[0],
            "variant": metadata.get("variant") or parts[1],
            "algorithm": metadata.get("algorithm") or parts[2],
            "encoder": metadata.get("encoder") or parts[3],
            "eval_tag": run_tag.removeprefix("eval_"),
            "run_tag": run_tag,
            "seed": seed,
            "num_eval": int(metadata.get("num_evaluations") or 0),
            "success": success,
            "result_file": str(result_path),
        }
        key = (row["task"], row["algorithm"], row["eval_tag"], row["seed"],
               row["variant"])
        if key in seen:
            raise ValueError(
                f"multiple saved evaluations for {key}: {seen[key]} and {result_path}"
            )
        seen[key] = result_path
        rows.append(row)

    if warn:
        for path, reason in skipped:
            print(f"  - skipped {path.relative_to(real_dir)}: {reason}", file=sys.stderr)
        for path, name in unverified:
            print(f"  ! UNVERIFIED {path.relative_to(real_dir)}: checkpoint "
                  f"{name or '(none recorded)'} is in no handoff manifest -- "
                  f"provenance not established", file=sys.stderr)
    return rows


def print_table(rows):
    # data[task][algorithm][eval_tag][seed] = success
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    tags_seen = []
    for row in rows:
        task, algorithm, tag, seed = (
            row["task"], row["algorithm"], row["eval_tag"], row["seed"])
        data[task][algorithm][tag][seed] = row["success"]
        if tag not in tags_seen:
            tags_seen.append(tag)

    preferred = {"Demo": 0, "jitter": 1}
    tags_seen.sort(key=lambda tag: (preferred.get(tag, len(preferred)), tag))
    for task in sorted(data):
        print(f"\n## {task}")
        for algorithm in sorted(data[task]):
            tags = [tag for tag in tags_seen if tag in data[task][algorithm]]
            print(f"\n=== {algorithm} (real-robot success) ===")
            print("seed | " + " ".join(f"{tag:>8}" for tag in tags))
            seeds = sorted({seed for tag in tags for seed in data[task][algorithm][tag]})
            for seed in seeds:
                print(f"{seed:>4} | " + " ".join(
                    f"{data[task][algorithm][tag].get(seed, float('nan')):>8.3f}"
                    for tag in tags))
            means = {
                tag: sum(data[task][algorithm][tag].values())
                     / len(data[task][algorithm][tag])
                for tag in tags if data[task][algorithm][tag]
            }
            print("mean | " + " ".join(
                f"{means.get(tag, float('nan')):>8.3f}" for tag in tags))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("real_dir", nargs="?", default=str(DEFAULT_REAL_DIR),
                        help="real-robot result tree (default: %(default)s)")
    parser.add_argument("--handoff-manifest", action="append", default=None,
                        help="handoff manifest to verify against; repeatable. Default: "
                             "both the attractor and position manifests. Pass '' once "
                             "to disable hash filtering entirely.")
    parser.add_argument("--include-mock", action="store_true",
                        help="include offline mock runs (debugging only)")
    args = parser.parse_args()
    manifests = args.handoff_manifest
    if manifests is None:
        manifests = DEFAULT_MANIFESTS
    elif manifests == [""]:
        manifests = None
    rows = load_real_evaluations(args.real_dir, manifests, args.include_mock)
    print_table(rows)


if __name__ == "__main__":
    main()
