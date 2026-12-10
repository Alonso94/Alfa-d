#!/usr/bin/env python
"""Rebuild checkpoints/handoff/ from the sim proxy, refusing to ship a bad artifact.

Three failure modes have already reached the rig once each, all silent, all producing
a checkpoint that looked fine:
  1. the jitter checkpoint carrying the UNCHANGED Demo weights (a pre-adaptation
     evaluation won best-checkpoint selection);
  2. selection landing on the first evaluation point, before the algorithm's first
     weight update (ties on a saturating metric resolved to the earliest candidate);
  3. selection scored on a variant the policy is neither adapted to nor deployed under.
Each is asserted here, so a regression is caught before robot time is spent on it.
"""
import argparse, hashlib, json, sys
from pathlib import Path

import torch

TASKS = {"MoveToRegion": ["PPO", "LAPO", "SMODICE", "GAIFO", "LABCO"],
         "FixColour":    ["PPO", "LAPO", "SMODICE", "GAIFO", "LABCO"],
         "MoveToCorner": ["PPO", "SMODICE", "GAIFO"]}


def weight_sig(payload):
    h = hashlib.md5()
    for k, v in sorted(payload["algorithm_state"].items()):
        if hasattr(v, "numel"):
            h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="checkpoints/sim_proxy")
    ap.add_argument("--dst", default="checkpoints/handoff")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--select_variant", default="RealResetJitter")
    ap.add_argument("--min_step", type=int, default=1,
                    help="reject a checkpoint selected at or before this step")
    ap.add_argument("--force", action="store_true", help="copy even if checks fail")
    a = ap.parse_args()

    src, dst = Path(a.src), Path(a.dst)
    dst.mkdir(parents=True, exist_ok=True)
    for old in dst.glob("*.pt"):
        old.unlink()

    manifest, problems = {}, []
    for task, algos in TASKS.items():
        for algo in algos:
            for seed in a.seeds:
                paths = {st: src / f"{task}_{algo}_{st}_seed{seed}.best.pt"
                         for st in ("Demo", "jitter")}
                if not all(p.exists() for p in paths.values()):
                    problems.append(f"{task}/{algo}/seed{seed}: missing "
                                    f"{[st for st, p in paths.items() if not p.exists()]}")
                    continue
                loaded = {st: torch.load(p, map_location="cpu", weights_only=False)
                          for st, p in paths.items()}
                sigs = {st: weight_sig(o) for st, o in loaded.items()}

                # (1) the curriculum must actually be in the jitter weights
                if sigs["Demo"] == sigs["jitter"]:
                    problems.append(f"{task}/{algo}/seed{seed}: jitter weights IDENTICAL to Demo")
                for st, o in loaded.items():
                    sel = o.get("selection") or {}
                    # (2) selection must be past the first evaluation
                    if (sel.get("step") or 0) <= a.min_step:
                        problems.append(f"{task}/{algo}/seed{seed}/{st}: selected at step "
                                        f"{sel.get('step')} (<= {a.min_step})")
                    # (3) and scored on the deployment regime
                    if a.select_variant and sel.get("variant") != a.select_variant:
                        problems.append(f"{task}/{algo}/seed{seed}/{st}: selected on "
                                        f"{sel.get('variant')!r}, expected {a.select_variant!r}")
                for st, p in paths.items():
                    out = dst / p.name
                    out.write_bytes(p.read_bytes())
                    manifest[p.name] = {
                        "task": task, "algorithm": algo, "stage": st, "seed": seed,
                        "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                        "bytes": p.stat().st_size,
                        "weight_sig": sigs[st],
                        "selection": loaded[st].get("selection"),
                        "interaction_steps": loaded[st].get("interaction_steps"),
                    }

    (dst / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(f"staged {len(manifest)} checkpoints in {dst}")
    if problems:
        print(f"\n{len(problems)} PROBLEM(S):")
        for p in problems[:20]:
            print("  " + p)
        if not a.force:
            print("\nNOT SAFE TO SHIP. Re-run the affected stage, or pass --force to override.")
            sys.exit(1)
    else:
        print("all checks passed: jitter weights differ from Demo, selection past the "
              f"first eval, scored on {a.select_variant}")


if __name__ == "__main__":
    main()
