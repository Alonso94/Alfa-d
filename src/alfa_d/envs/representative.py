"""Is a new real-world trial representative of the paper's recorded behaviour?

The reference is the paper evaluation of the SAME checkpoint (the trial records
under benchmark_results/real_world/.../eval_<stage>/<seed>.trials.jsonl, each
pointing at its states.npz). A new trial is representative when

  1. its outcome (success / failure, with the paper's per-task metric) occurs
     in the reference, and
  2. its behaviour distance to the nearest reference trial of that outcome is
     within the reference's own spread: the q-quantile (default 0.9) of the
     leave-one-out nearest-neighbour distances among those reference trials.

  3. it is closer to that reference than to any other algorithm's paper trial
     of the same outcome on this task (``competitor_trials``).

Behaviour distance = mean per-step end-effector distance (paths padded with
their last point to equal length) + mean distance between final object
positions, all in normalized arena units. Outcome groups with fewer than two
reference trials borrow the threshold from the checkpoint's whole pool; every
threshold is floored at ``min_threshold``.
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

# Paper metric per task (scripts/make_real_seed_table.py): FixColour is scored by
# whether all blocks were ever fixed, MoveToRegion by containment at the end.
SCORE_KEY = {"MoveToRegion": "score_terminal"}
RESULTS_ROOT = Path("benchmark_results/real_world/single/realrobot")


def outcome(score):
    return "success" if score is not None and score >= 1.0 - 1e-6 else "failure"


def _features(states, names, robot_index):
    states = np.asarray(states, dtype=float)
    path = states[:, robot_index, :2]
    objects = {n: states[-1, i, :2] for i, n in enumerate(names)
               if i != robot_index and not n.startswith("goal")}
    return path, objects


def behaviour_distance(a, b):
    (path_a, obj_a), (path_b, obj_b) = a, b
    n = max(len(path_a), len(path_b))
    pad = lambda p: np.vstack([p, np.repeat(p[-1:], n - len(p), axis=0)])
    d = float(np.linalg.norm(pad(path_a) - pad(path_b), axis=1).mean())
    shared = sorted(set(obj_a) & set(obj_b))
    if shared:
        d += float(np.mean([np.linalg.norm(obj_a[k] - obj_b[k]) for k in shared]))
    return d


def _load_trials(files, score_key):
    trials = []
    for path in files:
        for line in Path(path).read_text().splitlines():
            t = json.loads(line)
            if t.get("faults"):
                continue
            z = np.load(t["trajectory_states"])
            names = [str(n) for n in z["entity_names"]]
            trials.append({"idx": t["trial_idx"], "source": str(path),
                           "outcome": outcome(t[score_key]),
                           "features": _features(z["states"], names, int(z["robot_entity_index"]))})
    return trials


def competitor_trials(task, algorithm, root=RESULTS_ROOT, tags=("Demo", "jitter")):
    """Paper trials of every OTHER algorithm on this task (all stages and seeds)."""
    files = [f for tag in tags for f in sorted(Path(root).glob(f"{task}/Demo/*/*/eval_{tag}/*.trials.jsonl"))
             if f.parts[-4] != algorithm]
    return _load_trials(files, SCORE_KEY.get(task, "score_ever_max"))


class ReferenceSet:
    def __init__(self, task, algorithm, stage, seed, root=RESULTS_ROOT, quantile=0.9,
                 min_threshold=0.15, competitors=None):
        self.task, self.score_key = task, SCORE_KEY.get(task, "score_ever_max")
        pattern = f"{task}/Demo/{algorithm}/*/eval_{stage}/{seed}.trials.jsonl"
        files = sorted(Path(root).glob(pattern))
        if not files:
            raise FileNotFoundError(f"no paper trials matching {Path(root) / pattern}")
        self.source = str(files[0])
        self.trials = _load_trials(files[:1], self.score_key)
        self.competitors = list(competitors or [])
        self.counts = Counter(t["outcome"] for t in self.trials)
        self.quantile = quantile
        self.threshold = {o: self._threshold([t for t in self.trials if t["outcome"] == o])
                          for o in self.counts}
        pool = self._threshold(self.trials)
        # The floor (~4 cm on the 55 cm arena) keeps a very consistent policy from
        # rejecting everything over a small recalibration offset.
        self.threshold = {o: max(thr if thr is not None else pool, min_threshold)
                          for o, thr in self.threshold.items()}

    def _threshold(self, group):
        if len(group) < 2:
            return None
        nn = [min(behaviour_distance(a["features"], b["features"]) for b in group if b is not a)
              for a in group]
        return float(np.quantile(nn, self.quantile))

    def assess(self, states, names, robot_index, scores):
        """-> dict(outcome, representative, distance, threshold, nearest_ref)."""
        score = (scores[-1] if self.score_key == "score_terminal" else max(scores)) if len(scores) else None
        result = {"outcome": outcome(score), "score": None if score is None else float(score),
                  "score_key": self.score_key, "reference": self.source}
        group = [t for t in self.trials if t["outcome"] == result["outcome"]]
        if not group:
            return {**result, "representative": False, "reason": "outcome never seen in the paper"}
        feats = _features(states, list(names), int(robot_index))
        dists = [behaviour_distance(feats, t["features"]) for t in group]
        k = int(np.argmin(dists))
        thr = self.threshold[result["outcome"]]
        # Must also look more like THIS method than any other: diverse policies
        # (GAIFO, PPO) have thresholds wide enough to admit other methods' paths.
        others = [behaviour_distance(feats, t["features"]) for t in self.competitors
                  if t["outcome"] == result["outcome"]]
        d_other = float(min(others)) if others else None
        closer = d_other is None or dists[k] <= d_other
        return {**result, "representative": bool(dists[k] <= thr and closer),
                "distance": float(dists[k]), "threshold": thr, "nearest_ref": int(group[k]["idx"]),
                "nearest_other_method_distance": d_other}


class RepresentativeTarget:
    """Counts representative trials per outcome until the requested quota is met."""

    def __init__(self, reference, need, max_stale_steps=None):
        self.reference = reference
        # An outcome the paper never produced cannot be asked of the robot.
        self.need = {o: n for o, n in need.items() if n > 0 and reference.counts.get(o)}
        self.got = Counter()
        # A policy acting on a frozen perception state can still produce a
        # paper-like path, so the behaviour test alone cannot reject it.
        self.max_stale_steps = max_stale_steps

    @property
    def done(self):
        return all(self.got[o] >= n for o, n in self.need.items())

    def assess(self, states, names, robot_index, scores, stale_steps=None):
        result = self.reference.assess(states, names, robot_index, scores)
        result["stale_steps"] = stale_steps
        if (self.max_stale_steps is not None and stale_steps is not None
                and stale_steps > self.max_stale_steps and result["representative"]):
            result.update(representative=False,
                          reason=f"perception state older than 1 s in {stale_steps} steps "
                                 f"(> {self.max_stale_steps})")
        wanted = self.got[result["outcome"]] < self.need.get(result["outcome"], 0)
        result["selected"] = bool(result["representative"] and wanted)
        if result["selected"]:
            self.got[result["outcome"]] += 1
        result["still_needed"] = {o: n - self.got[o] for o, n in self.need.items()}
        return result
