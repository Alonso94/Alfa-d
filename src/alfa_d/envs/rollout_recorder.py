"""Synchronised video + state recording of real-world evaluation rollouts.

Produces one session directory per run:

    session.json        provenance: args, checkpoint SHA, git revisions, camera
                        serials/intrinsics, detected goals, entity layout
    perception.svo2     the perception ZED, exactly the frames perception used
    recording.svo2      the external video ZED (own grab thread, camera rate)
    trial_XXX.npz       per-trial arrays (below)
    trial_XXX.json      per-trial scalars: scores, faults, occlusion flags, timing,
                        and the autonomous reset that started the trial (blocks
                        attempted/placed, interventions, socket outcomes, errors)
    robot_config.yaml / arena_robot_calib.npz   copies of the rig files in use

Every SVO frame carries a host-clock timestamp (ns since epoch), and every
reset/step event here is stamped with ``time.time_ns()`` on the same clock, so a
trial's video segment is ``[t_reset_start, t_step_end[-1]]`` and each frame maps
to the step whose ``[t_step_start, t_step_end]`` window contains it.

trial_XXX.npz arrays (T = executed steps; E entities x F features, the newest
frame of the policy observation, rows named by ``entity_names``):
    states        [T+1, E, F]  perceived state after reset, then after each step
    actions       [T, A]       raw policy output
    actions_sent  [T, 2]       the clipped planar command handed to the robot
    scores        [T]          task eval score after each step
    rewards       [T]
    t_step_start, t_step_end [T]  int64 ns
    t_reset_start, t_reset_end    int64 ns
"""
import json
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np


def _git_revision(path):
    try:
        rev = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(path), "status", "--porcelain"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return {"commit": rev, "dirty": bool(dirty)}
    except (OSError, subprocess.CalledProcessError):
        return None


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


class _RecordingCamera:
    """Grab loop for the external video camera; the ZED SDK writes each grab."""

    def __init__(self, spec, path):
        from miracle.real_world.perception import open_camera
        self.camera = open_camera(spec)
        self.camera.start_recording(path)
        self.frames = 0
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            try:
                self.camera.grab()
                self.frames += 1
            except RuntimeError:
                time.sleep(0.005)

    def close(self):
        self._running = False
        self._thread.join(timeout=2.0)
        self.camera.stop_recording()
        self.camera.close()


class RolloutRecorder:
    def __init__(self, session_dir, env, recording_camera=None, metadata=None, robot_config=None):
        self.dir = Path(session_dir)
        self.env = env                      # alfa_d RealWorldEnv
        self.recording_camera = recording_camera
        self.metadata = dict(metadata or {})
        self.robot_config = robot_config
        self._recorder = None
        self._perception_camera = None
        self._trial = None
        self.trial_count = 0
        self.target = None      # optional RepresentativeTarget: assess + stop when met

    @property
    def done(self):
        """True once the representative-trial quota is met (rollout stops early)."""
        return self.target is not None and self.target.done

    # session -------------------------------------------------------------
    def start(self):
        self.dir.mkdir(parents=True, exist_ok=False)
        perception = getattr(self.env.env, "perception", None)
        camera = getattr(perception, "camera", None)
        if camera is not None and hasattr(camera, "start_recording"):
            camera.start_recording(self.dir / "perception.svo2")
            self._perception_camera = camera
        else:
            print("RolloutRecorder: perception camera cannot record (not a ZED) -- "
                  "logging states without the perception video")
        if self.recording_camera:
            self._recorder = _RecordingCamera(self.recording_camera, self.dir / "recording.svo2")
        self._copy_rig_files()
        self._write_session(started=True)
        print(f"RolloutRecorder: recording session to {self.dir}")

    def close(self):
        if self._recorder is not None:
            self._recorder.close()
        if self._perception_camera is not None:
            self._perception_camera.stop_recording()
        self._write_session(started=False)
        print(f"RolloutRecorder: {self.trial_count} trial(s) saved under {self.dir}")

    def _copy_rig_files(self):
        from miracle.real_world.control import CONFIG_DIR, _load_config
        cfg = _load_config(self.robot_config)
        if self.robot_config:
            shutil.copy2(self.robot_config, self.dir / "robot_config.yaml")
        calib = Path(cfg.get("calibration", {}).get("file", "arena_robot_calib.npz"))
        calib = calib if calib.is_absolute() else Path(CONFIG_DIR) / calib
        if calib.exists():
            shutil.copy2(calib, self.dir / calib.name)
        self.metadata["calibration_file"] = str(calib)

    def _write_session(self, started):
        import miracle
        perception = getattr(self.env.env, "perception", None)
        camera = self._perception_camera
        info = dict(self.metadata)
        info.update({
            "git": {"alfa_d": _git_revision(Path(__file__).resolve().parents[3]),
                    "miracle": _git_revision(Path(miracle.__file__).resolve().parents[1])},
            "perception_camera": {
                "serial": camera.serial() if camera is not None else None,
                "intrinsics": _jsonable(camera.intrinsics()) if camera is not None else None,
                "video": "perception.svo2" if camera is not None else None,
                "cache_camera_pose": getattr(perception, "_cache_pose", None)},
            "recording_camera": {"spec": self.recording_camera,
                                 "video": "recording.svo2" if self._recorder else None,
                                 "frames": self._recorder.frames if self._recorder else None},
            "goals": [{"name": g.name, "xy": _jsonable(getattr(g, "xy", None))}
                      for g in (getattr(perception, "goals", None) or [])],
            "trials": self.trial_count,
            "t_session_start" if started else "t_session_end": time.time_ns(),
        })
        path = self.dir / "session.json"
        if not started and path.exists():
            info = {**json.loads(path.read_text()), **info}
        path.write_text(json.dumps(_jsonable(info), indent=2))

    # rollout hooks (called from RealWorldEnv.rollout) ---------------------
    def _reset_stats(self):
        """Snapshot of the arm interface's cumulative autonomous-reset counters."""
        stats = getattr(getattr(self.env.env, "robot", None), "reset_stats", None)
        if stats is None:
            return None
        return {"attempted": stats.blocks_attempted, "placed": stats.blocks_placed,
                "first_pass": stats.blocks_first_pass, "interventions": stats.interventions,
                "sockets": dict(stats.socket_outcomes), "errors_mm": list(stats.place_errors_mm),
                "durations_s": list(stats.durations_s)}

    def reset_started(self):
        self._trial = {"t_reset_start": time.time_ns(), "states": [], "actions": [],
                       "actions_sent": [], "scores": [], "rewards": [], "faults": [],
                       "occlusion": [], "t_step_start": [], "t_step_end": [],
                       "reset_stats_before": self._reset_stats()}

    def reset_done(self, obs, entity_names, entity_types, robot_entity_index):
        self._trial.update(t_reset_end=time.time_ns(), entity_names=list(entity_names),
                           entity_types=list(entity_types),
                           robot_entity_index=int(robot_entity_index))
        self._trial["states"].append(np.asarray(obs["observation"])[0, -1].copy())
        before, after = self._trial.pop("reset_stats_before"), self._reset_stats()
        if before is not None and after is not None:
            d = {k: after[k] - before[k] for k in ("attempted", "placed", "first_pass", "interventions")}
            d["sockets"] = {k: v - before["sockets"].get(k, 0) for k, v in after["sockets"].items()
                            if v - before["sockets"].get(k, 0)}
            d["place_errors_mm"] = after["errors_mm"][len(before["errors_mm"]):]
            d["place_durations_s"] = after["durations_s"][len(before["durations_s"]):]
            # A showcase reset actually moved blocks and placed all of them unaided.
            d["success"] = bool(d["attempted"] > 0 and d["placed"] == d["attempted"]
                                and d["interventions"] == 0)
            self._trial["reset"] = d

    def step(self, actions, obs, reward, info, t_start):
        trial = self._trial
        raw = np.asarray(actions, dtype=np.float32).reshape(-1)
        trial["t_step_start"].append(t_start)
        trial["t_step_end"].append(time.time_ns())
        trial["actions"].append(raw)
        trial["actions_sent"].append(np.clip(raw[:2], -1.0, 1.0))
        trial["states"].append(np.asarray(obs["observation"])[0, -1].copy())
        trial["scores"].append(float(np.asarray(info["eval_score"]).reshape(-1)[0]))
        trial["rewards"].append(float(np.asarray(reward).reshape(-1)[0]))
        trial["faults"].append(info.get("fault"))
        trial["occlusion"].append(list(info.get("occlusion_tip_proxy") or []))
        # Perception health: how old the state the policy acted on was, and the
        # cumulative built / dropped / cached-pose frame counters.
        stats = getattr(getattr(self.env.env, "perception", None), "stats", None)
        if stats is not None:
            last = stats.get("last_ok_ns")
            trial.setdefault("perception", []).append(
                [-1.0 if last is None else (trial["t_step_end"][-1] - last) / 1e6,
                 stats["ok"], stats["failed"], stats["cached_pose"]])

    def trial_done(self, summary=None):
        trial, idx = self._trial, self.trial_count
        stem = self.dir / f"trial_{idx:03d}"
        np.savez_compressed(
            stem.with_suffix(".npz"),
            states=np.stack(trial["states"]).astype(np.float32),
            actions=np.asarray(trial["actions"], np.float32).reshape(len(trial["actions"]), -1),
            actions_sent=np.asarray(trial["actions_sent"], np.float32).reshape(-1, 2),
            scores=np.asarray(trial["scores"], np.float32),
            rewards=np.asarray(trial["rewards"], np.float32),
            t_step_start=np.asarray(trial["t_step_start"], np.int64),
            t_step_end=np.asarray(trial["t_step_end"], np.int64),
            t_reset_start=np.int64(trial["t_reset_start"]),
            t_reset_end=np.int64(trial["t_reset_end"]),
            entity_names=np.asarray(trial["entity_names"]),
            entity_types=np.asarray(trial["entity_types"]),
            robot_entity_index=np.int64(trial["robot_entity_index"]),
            # [T, 4]: state age at the step (ms), cumulative ok / failed / cached-pose frames
            perception=np.asarray(trial.get("perception", []), np.float64).reshape(-1, 4),
        )
        scores = trial["scores"]
        health = np.asarray(trial.get("perception", []), np.float64).reshape(-1, 4)
        if len(health):
            frames = health[-1, 1:] - health[0, 1:]
            built, failed, cached = frames
            health = {"state_age_ms_median": float(np.median(health[:, 0])),
                      "state_age_ms_max": float(health[:, 0].max()),
                      "steps_with_state_older_than_1s": int((health[:, 0] > 1000).sum()),
                      "frames_failed_fraction": float(failed / max(built + failed, 1)),
                      "frames_cached_pose_fraction": float(cached / max(built, 1))}
        else:
            health = None
        record = {
            "trial_idx": idx,
            "num_steps": len(scores),
            "score_terminal": scores[-1] if scores else None,
            "score_ever_max": max(scores) if scores else None,
            "faults": [f for f in trial["faults"] if f],
            "occlusion_tip_proxy": trial["occlusion"],
            "t_reset_start": trial["t_reset_start"],
            "t_reset_end": trial["t_reset_end"],
            "t_trial_end": trial["t_step_end"][-1] if trial["t_step_end"] else trial["t_reset_end"],
            "entity_names": trial["entity_names"],
            "robot_entity_index": trial["robot_entity_index"],
            "reset": trial.get("reset"),    # autonomous-reset outcome for THIS trial's reset
            "perception_health": health,
        }
        record.update(_jsonable(summary or {}))
        if self.target is not None and scores:
            record["representative"] = self.target.assess(
                np.stack(trial["states"]), trial["entity_names"], trial["robot_entity_index"],
                np.asarray(scores),
                stale_steps=health["steps_with_state_older_than_1s"] if health else None)
        stem.with_suffix(".json").write_text(json.dumps(_jsonable(record), indent=2))
        self.trial_count += 1
        self._trial = None
        print(f"RolloutRecorder: trial {idx} saved (score_ever_max={record['score_ever_max']}, "
              f"score_terminal={record['score_terminal']})")
        if health:
            print(f"  perception: state age median {health['state_age_ms_median']:.0f} ms, "
                  f"max {health['state_age_ms_max']:.0f} ms, {health['steps_with_state_older_than_1s']} "
                  f"step(s) > 1 s, frames dropped {100 * health['frames_failed_fraction']:.0f}%, "
                  f"cached pose {100 * health['frames_cached_pose_fraction']:.0f}%")
        rep = record.get("representative")
        if rep:
            verdict = "SELECTED" if rep["selected"] else ("representative, not needed"
                                                          if rep["representative"] else
                                                          f"not representative {rep.get('reason', '')}")
            print(f"  {rep['outcome']}: {verdict} (distance {rep.get('distance', float('nan')):.3f} "
                  f"<= {rep.get('threshold', float('nan')):.3f}? other method "
                  f"{rep.get('nearest_other_method_distance')}); still needed {rep['still_needed']}")
