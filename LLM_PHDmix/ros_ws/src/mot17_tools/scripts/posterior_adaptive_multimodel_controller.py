#!/usr/bin/env python3
import csv
import datetime
import json
import math
import os
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

import rospy
from phd_msgs.msg import ParticleArray
from phd_msgs.srv import SetModeTransition, SetModeMotionParams
from std_msgs.msg import Int32, String


MODE_NAME_TO_ID = {"static": 0, "grw": 1, "cv": 2}


@dataclass(frozen=True)
class ActionSpec:
    name: str
    diag_delta: float = 0.0
    prior_delta_by_mode: Dict[int, float] = field(default_factory=dict)
    cov_scale_by_mode: Dict[int, float] = field(default_factory=dict)
    birth_scale_by_mode: Dict[int, float] = field(default_factory=dict)
    survival_scale_by_mode: Dict[int, float] = field(default_factory=dict)
    preferred_mode: Optional[int] = None


def _parse_mode_ids(raw: Any) -> List[int]:
    if isinstance(raw, list):
        items = raw
    else:
        items = str(raw).split(",")
    out: List[int] = []
    for item in items:
        item = str(item).strip()
        if not item:
            continue
        out.append(int(item))
    return out


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def _safe_sqrt(value: float) -> float:
    return math.sqrt(max(1e-12, value))


def _normalize(values: List[float]) -> List[float]:
    if not values:
        return []
    clipped = [max(0.0, float(v)) for v in values]
    total = sum(clipped)
    if total <= 0.0:
        return [1.0 / float(len(clipped)) for _ in clipped]
    return [v / total for v in clipped]


def _safe_float_map(raw: Any) -> Dict[str, float]:
    if not isinstance(raw, dict):
        return {}
    out: Dict[str, float] = {}
    for key, value in raw.items():
        try:
            out[str(key)] = float(value)
        except Exception:
            continue
    return out


def _safe_int_map(raw: Any) -> Dict[str, int]:
    if not isinstance(raw, dict):
        return {}
    out: Dict[str, int] = {}
    for key, value in raw.items():
        try:
            out[str(key)] = int(value)
        except Exception:
            continue
    return out


def _parse_bool(raw: Any, default: bool) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    text = str(raw).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default


class PosteriorAdaptiveMultiModelController:
    def __init__(self) -> None:
        self.target_type = str(rospy.get_param("~type", "person")).strip()
        self.mode_ids = _parse_mode_ids(rospy.get_param("~mode_ids", "0,1,2"))
        self.phd_topic = str(rospy.get_param("~phd_topic", "/phd"))
        self.telemetry_topic = str(
            rospy.get_param("~telemetry_topic", "/phd_filter/telemetry")
        )
        self.use_telemetry = _parse_bool(
            rospy.get_param("~use_telemetry", True), True
        )
        self.frame_topic = str(rospy.get_param("~frame_topic", "/mot17/frame"))
        self.decision_topic = str(rospy.get_param("~decision_topic", "/vlm/decision"))
        self.trigger_topic = str(rospy.get_param("~trigger_topic", "/vlm/trigger"))
        self.transition_service = str(
            rospy.get_param("~transition_service", "/phd_filter/set_mode_transition")
        )
        self.params_service = str(
            rospy.get_param("~params_service", "/phd_filter/set_mode_motion_params")
        )
        self.log_csv_path = os.path.expanduser(
            rospy.get_param(
                "~log_csv", "~/.ros/posterior_adaptive_multimodel_controller.csv"
            )
        )

        self.window_size = int(rospy.get_param("~window_size", 30))
        self.telemetry_window = int(
            rospy.get_param("~telemetry_window", self.window_size)
        )
        self.update_every_frames = int(rospy.get_param("~update_every_frames", 10))
        self.prior_alpha = float(rospy.get_param("~prior_alpha", 0.35))
        self.min_particles = int(rospy.get_param("~min_particles", 10))
        self.min_total_weight = float(rospy.get_param("~min_total_weight", 0.1))
        self.diag_min = float(rospy.get_param("~diag_min", 0.75))
        self.diag_max = float(rospy.get_param("~diag_max", 0.98))
        self.high_entropy_threshold = float(
            rospy.get_param("~high_entropy_threshold", 0.80)
        )
        self.high_entropy_frames = int(
            rospy.get_param("~high_entropy_frames", 60)
        )
        self.low_total_weight_frames = int(
            rospy.get_param("~low_total_weight_frames", 30)
        )
        self.dominant_flip_window = int(
            rospy.get_param("~dominant_flip_window", 90)
        )
        self.dominant_flip_reset_threshold = int(
            rospy.get_param("~dominant_flip_reset_threshold", 4)
        )
        self.reset_cooldown_frames = int(
            rospy.get_param("~reset_cooldown_frames", 60)
        )
        self.field_freeze_frames = int(
            rospy.get_param("~field_freeze_frames", 30)
        )
        self.max_update_failures = int(
            rospy.get_param("~max_update_failures", 5)
        )
        self.survival_prob_min = float(
            rospy.get_param("~survival_prob_min", 0.50)
        )
        self.survival_prob_max = float(
            rospy.get_param("~survival_prob_max", 0.999)
        )
        self.birth_rate_max = float(rospy.get_param("~birth_rate_max", 0.10))
        self.cov_min = float(rospy.get_param("~cov_min", 1e-4))
        self.cov_max = float(rospy.get_param("~cov_max", 25.0))
        self.cov_correlation_limit = float(
            rospy.get_param("~cov_correlation_limit", 0.8)
        )
        self.min_reset_interval_frames = int(
            rospy.get_param("~min_reset_interval_frames", 60)
        )

        self.learning_mode = str(
            rospy.get_param("~learning_mode", "rule")
        ).strip().lower()
        if self.learning_mode not in {"rule", "bandit", "hybrid"}:
            rospy.logwarn(
                "unknown learning_mode=%s, falling back to rule", self.learning_mode
            )
            self.learning_mode = "rule"
        self.enable_reset = _parse_bool(
            rospy.get_param("~enable_reset", True), True
        )
        self.use_scene_prior_bounds = _parse_bool(
            rospy.get_param("~use_scene_prior_bounds", True), True
        )
        self.update_mode_params = _parse_bool(
            rospy.get_param("~update_mode_params", True), True
        )
        self.action_hold_frames = int(
            rospy.get_param("~action_hold_frames", self.update_every_frames)
        )
        self.bandit_min_observations = int(
            rospy.get_param("~bandit_min_observations", 1)
        )
        self.bandit_exploration_weight = float(
            rospy.get_param("~bandit_exploration_weight", 0.12)
        )
        self.bandit_prior_shift = float(
            rospy.get_param("~bandit_prior_shift", 0.04)
        )
        self.bandit_diag_shift = float(
            rospy.get_param("~bandit_diag_shift", 0.015)
        )
        self.bandit_cov_push = float(rospy.get_param("~bandit_cov_push", 0.03))
        self.bandit_birth_push = float(
            rospy.get_param("~bandit_birth_push", 0.08)
        )
        self.particle_budget = float(
            rospy.get_param(
                "~particle_budget",
                6000.0 if self.target_type == "person" else 4500.0,
            )
        )
        self.reward_support_weight = float(
            rospy.get_param("~reward_support_weight", 1.6)
        )
        self.reward_clutter_weight = float(
            rospy.get_param("~reward_clutter_weight", 1.1)
        )
        self.reward_birth_weight = float(
            rospy.get_param("~reward_birth_weight", 0.18)
        )
        self.reward_removed_weight = float(
            rospy.get_param("~reward_removed_weight", 0.10)
        )
        self.reward_entropy_weight = float(
            rospy.get_param("~reward_entropy_weight", 0.35)
        )
        self.reward_particle_weight = float(
            rospy.get_param("~reward_particle_weight", 0.20)
        )

        self._last_frame: Optional[int] = None
        self._history: Deque[Dict[str, Any]] = deque(
            maxlen=max(self.window_size, self.dominant_flip_window)
        )
        self._telemetry_history: Deque[Dict[str, Any]] = deque(
            maxlen=max(self.telemetry_window, self.window_size)
        )
        self._dominant_history: Deque[int] = deque(maxlen=self.dominant_flip_window)
        self._field_state: Dict[str, Dict[str, int]] = {}
        self._current_priors = self._load_priors_from_param()
        self._current_params = {
            mode_id: self._load_current_params(mode_id) for mode_id in self.mode_ids
        }
        self._high_entropy_streak = 0
        self._low_weight_streak = 0
        self._consecutive_update_failures = 0
        self._awaiting_reset = False
        self._last_reset_signal_frame: Optional[int] = None
        self._last_vlm_frame: Optional[int] = None
        self._last_action_frame: Optional[int] = None
        self._last_action_name = "hold"
        self._last_reward: Optional[float] = None
        self._pending_action_eval: Optional[Dict[str, Any]] = None
        self._actions = self._build_actions()
        self._action_stats: Dict[str, Dict[str, float]] = {
            name: {"count": 0.0, "value": 0.0} for name in self._actions
        }

        self._setup_log()
        rospy.loginfo("waiting for %s", self.transition_service)
        rospy.wait_for_service(self.transition_service)
        rospy.loginfo("waiting for %s", self.params_service)
        rospy.wait_for_service(self.params_service)
        self._transition_srv = rospy.ServiceProxy(
            self.transition_service, SetModeTransition
        )
        self._params_srv = rospy.ServiceProxy(self.params_service, SetModeMotionParams)
        self._trigger_pub = rospy.Publisher(
            self.trigger_topic, String, queue_size=10, latch=False
        )
        rospy.Subscriber(self.frame_topic, Int32, self._on_frame, queue_size=100)
        rospy.Subscriber(self.phd_topic, ParticleArray, self._on_phd, queue_size=10)
        rospy.Subscriber(self.decision_topic, String, self._on_decision, queue_size=50)
        if self.use_telemetry:
            rospy.Subscriber(
                self.telemetry_topic, String, self._on_telemetry, queue_size=50
            )

    def _setup_log(self) -> None:
        path = self.log_csv_path
        if os.path.exists(path):
            base, ext = os.path.splitext(path)
            if not ext:
                ext = ".csv"
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            path = f"{base}_{ts}{ext}"
            self.log_csv_path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._log_f = open(path, "w", newline="", encoding="utf-8")
        self._log_w = csv.writer(self._log_f)
        self._log_w.writerow(
            [
                "time_sec",
                "frame",
                "type",
                "entropy",
                "support_ratio",
                "clutter_ratio",
                "reward",
                "action",
                "priors",
                "diag_strength",
                "dominant_mode",
                "flip_count",
                "reset_triggered",
                "update_ok",
                "message",
            ]
        )
        self._log_f.flush()

    def _log(
        self,
        frame: int,
        entropy: Optional[float],
        support_ratio: Optional[float],
        clutter_ratio: Optional[float],
        reward: Optional[float],
        action_name: str,
        priors: List[float],
        diag_strength: Optional[float],
        dominant_mode: Optional[int],
        flip_count: int,
        reset_triggered: bool,
        update_ok: bool,
        message: str,
    ) -> None:
        self._log_w.writerow(
            [
                f"{rospy.Time.now().to_sec():.9f}",
                frame,
                self.target_type,
                "" if entropy is None else f"{entropy:.6f}",
                "" if support_ratio is None else f"{support_ratio:.6f}",
                "" if clutter_ratio is None else f"{clutter_ratio:.6f}",
                "" if reward is None else f"{reward:.6f}",
                action_name,
                json.dumps(priors),
                "" if diag_strength is None else f"{diag_strength:.6f}",
                "" if dominant_mode is None else dominant_mode,
                flip_count,
                "1" if reset_triggered else "0",
                "1" if update_ok else "0",
                message,
            ]
        )
        self._log_f.flush()

    def _build_actions(self) -> Dict[str, ActionSpec]:
        actions: Dict[str, ActionSpec] = {
            "hold": ActionSpec(name="hold"),
            "stabilize": ActionSpec(
                name="stabilize",
                diag_delta=self.bandit_diag_shift,
                cov_scale_by_mode={
                    mode_id: 1.0 - 0.5 * self.bandit_cov_push for mode_id in self.mode_ids
                },
                birth_scale_by_mode={
                    mode_id: 1.0 - self.bandit_birth_push for mode_id in self.mode_ids
                },
                survival_scale_by_mode={
                    mode_id: 1.01 for mode_id in self.mode_ids
                },
            ),
            "expand": ActionSpec(
                name="expand",
                diag_delta=-self.bandit_diag_shift,
                cov_scale_by_mode={
                    mode_id: 1.0 + self.bandit_cov_push for mode_id in self.mode_ids
                },
                birth_scale_by_mode={
                    mode_id: 1.0 + 0.5 * self.bandit_birth_push
                    for mode_id in self.mode_ids
                },
                survival_scale_by_mode={
                    mode_id: 0.995 for mode_id in self.mode_ids
                },
            ),
            "suppress_birth": ActionSpec(
                name="suppress_birth",
                diag_delta=0.5 * self.bandit_diag_shift,
                cov_scale_by_mode={
                    mode_id: 1.0 - 0.25 * self.bandit_cov_push
                    for mode_id in self.mode_ids
                },
                birth_scale_by_mode={
                    mode_id: max(0.55, 1.0 - 1.5 * self.bandit_birth_push)
                    for mode_id in self.mode_ids
                },
            ),
        }
        if len(self.mode_ids) >= 2:
            first_mode = self.mode_ids[0]
            second_mode = self.mode_ids[1]
            actions["bias_first"] = ActionSpec(
                name="bias_first",
                diag_delta=0.5 * self.bandit_diag_shift,
                prior_delta_by_mode={
                    first_mode: self.bandit_prior_shift,
                    second_mode: -self.bandit_prior_shift,
                },
                cov_scale_by_mode={
                    first_mode: 1.0 - 0.25 * self.bandit_cov_push,
                    second_mode: 1.0 + 0.25 * self.bandit_cov_push,
                },
                preferred_mode=first_mode,
            )
            actions["bias_second"] = ActionSpec(
                name="bias_second",
                diag_delta=0.5 * self.bandit_diag_shift,
                prior_delta_by_mode={
                    first_mode: -self.bandit_prior_shift,
                    second_mode: self.bandit_prior_shift,
                },
                cov_scale_by_mode={
                    first_mode: 1.0 + 0.25 * self.bandit_cov_push,
                    second_mode: 1.0 - 0.25 * self.bandit_cov_push,
                },
                preferred_mode=second_mode,
            )
        return actions

    def _get_mode_ns(self, model_id: int) -> str:
        return f"/phd_filter/motion/{self.target_type}/mode_{model_id}"

    def _get_param(self, model_id: int, name: str, default: float) -> float:
        return float(rospy.get_param(f"{self._get_mode_ns(model_id)}/{name}", default))

    def _load_priors_from_param(self) -> List[float]:
        raw = rospy.get_param(
            f"/phd_filter/motion/multimode/{self.target_type}/mode_priors",
            [1.0 / float(len(self.mode_ids)) for _ in self.mode_ids],
        )
        if not isinstance(raw, list):
            return [1.0 / float(len(self.mode_ids)) for _ in self.mode_ids]
        return _normalize([float(v) for v in raw])

    def _load_current_params(self, model_id: int) -> Dict[str, float]:
        params = {
            "cov_xx": self._get_param(model_id, "cov_xx", 0.05),
            "cov_xy": self._get_param(model_id, "cov_xy", 0.0),
            "cov_yy": self._get_param(model_id, "cov_yy", 0.05),
            "survival_prob": self._get_param(model_id, "survival_prob", 0.99),
            "survival_dist": self._get_param(model_id, "survival_dist", 1.0),
            "birth_rate": self._get_param(model_id, "birth_rate", 0.02),
            "cov_vxvx": self._get_param(model_id, "cov_vxvx", 0.05),
            "cov_vxvy": self._get_param(model_id, "cov_vxvy", 0.0),
            "cov_vyvy": self._get_param(model_id, "cov_vyvy", 0.05),
        }
        if model_id == 0:
            params["cov_vxvx"] = 0.0
            params["cov_vxvy"] = 0.0
            params["cov_vyvy"] = 0.0
        return params

    def _build_transition_matrix(self, diag_strength: float) -> List[float]:
        diag = _clamp(diag_strength, self.diag_min, self.diag_max)
        n = len(self.mode_ids)
        if n <= 1:
            return [1.0]
        off = (1.0 - diag) / float(n - 1)
        matrix: List[float] = []
        for i in range(n):
            for j in range(n):
                matrix.append(diag if i == j else off)
        return matrix

    def _clamp_cov_block(
        self, xx: float, xy: float, yy: float
    ) -> Tuple[float, float, float]:
        xx = _clamp(xx, self.cov_min, self.cov_max)
        yy = _clamp(yy, self.cov_min, self.cov_max)
        xy_lim = self.cov_correlation_limit * _safe_sqrt(xx * yy)
        xy = _clamp(xy, -xy_lim, xy_lim)
        return xx, xy, yy

    def _sanitize_params(self, mode_id: int, params: Dict[str, float]) -> Dict[str, float]:
        out = dict(params)
        out["survival_prob"] = _clamp(
            out["survival_prob"], self.survival_prob_min, self.survival_prob_max
        )
        out["birth_rate"] = _clamp(out["birth_rate"], 0.0, self.birth_rate_max)
        out["survival_dist"] = max(0.1, float(out["survival_dist"]))
        out["cov_xx"], out["cov_xy"], out["cov_yy"] = self._clamp_cov_block(
            out["cov_xx"], out["cov_xy"], out["cov_yy"]
        )
        if mode_id == 2:
            out["cov_vxvx"], out["cov_vxvy"], out["cov_vyvy"] = self._clamp_cov_block(
                out["cov_vxvx"], out["cov_vxvy"], out["cov_vyvy"]
            )
        return out

    def _on_frame(self, msg: Int32) -> None:
        self._last_frame = int(msg.data)

    def _on_decision(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
        except Exception:
            return
        if str(payload.get("type", "")).strip() != self.target_type:
            return
        action = str(payload.get("action", "")).strip()
        if action in {
            "descriptor_updated",
            "dry_run_switch",
            "same_as_current_skip",
            "switched",
            "loop_reuse_cached",
        }:
            self._awaiting_reset = False
            self._last_vlm_frame = int(payload.get("frame", -1))
        elif action in {
            "infer_error",
            "no_image",
            "below_confidence_threshold",
        }:
            self._awaiting_reset = False

    def _extract_type_snapshot(self, payload: Dict[str, Any], field: str) -> Dict[str, Any]:
        section = payload.get(field, {})
        if not isinstance(section, dict):
            return {}
        by_type = section.get("by_type", {})
        if not isinstance(by_type, dict):
            return {}
        snapshot = by_type.get(self.target_type, {})
        if not isinstance(snapshot, dict):
            return {}
        return snapshot

    def _on_telemetry(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
        except Exception:
            return
        try:
            frame = int(payload.get("frame", -1))
        except Exception:
            return
        if frame < 0:
            return

        measurement_count_by_type = _safe_int_map(payload.get("measurement_count_by_type"))
        supported_count_by_type = _safe_int_map(
            payload.get("measurement_supported_count_by_type")
        )
        clutter_count_by_type = _safe_int_map(
            payload.get("measurement_clutter_like_count_by_type")
        )
        prior_birth_count_by_type = _safe_int_map(payload.get("prior_birth_count_by_type"))
        measurement_birth_count_by_type = _safe_int_map(
            payload.get("measurement_birth_count_by_type")
        )
        predict_removed_count_by_type = _safe_int_map(
            payload.get("predict_removed_count_by_type")
        )

        pre_snapshot = self._extract_type_snapshot(payload, "pre_update")
        post_snapshot = self._extract_type_snapshot(payload, "post_update")
        measurement_count = measurement_count_by_type.get(self.target_type, 0)
        supported_count = supported_count_by_type.get(self.target_type, 0)
        clutter_count = clutter_count_by_type.get(self.target_type, 0)
        prior_birth_count = prior_birth_count_by_type.get(self.target_type, 0)
        measurement_birth_count = measurement_birth_count_by_type.get(self.target_type, 0)
        predict_removed_count = predict_removed_count_by_type.get(self.target_type, 0)

        pre_particle_count = int(pre_snapshot.get("particle_count", 0))
        post_particle_count = int(post_snapshot.get("particle_count", 0))
        pre_total_weight = float(pre_snapshot.get("total_weight", 0.0))
        post_total_weight = float(post_snapshot.get("total_weight", 0.0))

        mode_weight_raw = _safe_float_map(post_snapshot.get("mode_weight"))
        mode_weights = _normalize(
            [mode_weight_raw.get(str(mode_id), 0.0) for mode_id in self.mode_ids]
        )

        entry = {
            "frame": frame,
            "measurement_count": measurement_count,
            "support_ratio": (
                float(supported_count) / float(measurement_count)
                if measurement_count > 0
                else 0.0
            ),
            "clutter_ratio": (
                float(clutter_count) / float(measurement_count)
                if measurement_count > 0
                else 0.0
            ),
            "prior_birth_ratio": (
                float(prior_birth_count) / float(max(1, pre_particle_count))
            ),
            "measurement_birth_ratio": (
                float(measurement_birth_count) / float(max(1, measurement_count))
                if measurement_count > 0
                else 0.0
            ),
            "predict_removed_ratio": (
                float(predict_removed_count) / float(max(1, pre_particle_count))
            ),
            "post_particle_count": post_particle_count,
            "post_total_weight": post_total_weight,
            "pre_total_weight": pre_total_weight,
            "particle_pressure": max(
                0.0, (float(post_particle_count) / max(1.0, self.particle_budget)) - 1.0
            ),
            "mode_weights": mode_weights,
        }
        self._telemetry_history.append(entry)

    def _compute_stats(self, msg: ParticleArray) -> Optional[Dict[str, Any]]:
        frame = self._last_frame
        if frame is None and msg.header.seq != 0:
            frame = int(msg.header.seq)
        if frame is None:
            return None

        accum: Dict[int, Dict[str, float]] = {
            mode_id: {
                "weight": 0.0,
                "speed_sum": 0.0,
                "speed_sq_sum": 0.0,
                "x_sum": 0.0,
                "y_sum": 0.0,
                "x_sq_sum": 0.0,
                "y_sq_sum": 0.0,
            }
            for mode_id in self.mode_ids
        }
        particle_count = 0
        total_weight = 0.0

        for particle in msg.particles:
            if particle.type != self.target_type:
                continue
            if particle.motion_model_id not in accum:
                continue
            mode_id = particle.motion_model_id
            weight = max(0.0, float(particle.w))
            speed = math.hypot(
                float(particle.velocity.linear.x),
                float(particle.velocity.linear.y),
            )
            x = float(particle.pose.position.x)
            y = float(particle.pose.position.y)
            accum[mode_id]["weight"] += weight
            accum[mode_id]["speed_sum"] += weight * speed
            accum[mode_id]["speed_sq_sum"] += weight * speed * speed
            accum[mode_id]["x_sum"] += weight * x
            accum[mode_id]["y_sum"] += weight * y
            accum[mode_id]["x_sq_sum"] += weight * x * x
            accum[mode_id]["y_sq_sum"] += weight * y * y
            total_weight += weight
            particle_count += 1

        if particle_count < self.min_particles:
            return {
                "frame": frame,
                "particle_count": particle_count,
                "total_weight": total_weight,
                "entropy": None,
            }
        if total_weight < self.min_total_weight:
            return {
                "frame": frame,
                "particle_count": particle_count,
                "total_weight": total_weight,
                "entropy": None,
            }

        weights = []
        speed_mean: Dict[int, float] = {}
        speed_var: Dict[int, float] = {}
        spread: Dict[int, float] = {}
        for mode_id in self.mode_ids:
            w = accum[mode_id]["weight"]
            weights.append(w / total_weight if total_weight > 0.0 else 0.0)
            if w <= 0.0:
                speed_mean[mode_id] = 0.0
                speed_var[mode_id] = 0.0
                spread[mode_id] = 0.0
                continue
            s_mean = accum[mode_id]["speed_sum"] / w
            s_var = max(0.0, (accum[mode_id]["speed_sq_sum"] / w) - s_mean * s_mean)
            x_mean = accum[mode_id]["x_sum"] / w
            y_mean = accum[mode_id]["y_sum"] / w
            pos_var = max(0.0, (accum[mode_id]["x_sq_sum"] / w) - x_mean * x_mean)
            pos_var += max(0.0, (accum[mode_id]["y_sq_sum"] / w) - y_mean * y_mean)
            speed_mean[mode_id] = s_mean
            speed_var[mode_id] = s_var
            spread[mode_id] = pos_var

        entropy = 0.0
        for prob in weights:
            if prob <= 0.0:
                continue
            entropy -= prob * math.log(prob)
        entropy /= math.log(float(len(self.mode_ids)))
        dominant_idx = max(range(len(weights)), key=lambda i: weights[i])
        dominant_mode = self.mode_ids[dominant_idx]
        return {
            "frame": frame,
            "particle_count": particle_count,
            "total_weight": total_weight,
            "entropy": entropy,
            "weights": weights,
            "speed_mean": speed_mean,
            "speed_var": speed_var,
            "spread": spread,
            "dominant_mode": dominant_mode,
        }

    def _dominant_flip_count(self) -> int:
        flips = 0
        prev: Optional[int] = None
        for mode_id in self._dominant_history:
            if prev is not None and mode_id != prev:
                flips += 1
            prev = mode_id
        return flips

    def _dominant_duration(self) -> int:
        if not self._dominant_history:
            return 0
        tail = self._dominant_history[-1]
        count = 0
        for mode_id in reversed(self._dominant_history):
            if mode_id != tail:
                break
            count += 1
        return count

    def _blend_priors(self, observed: List[float]) -> List[float]:
        return _normalize(
            [
                (1.0 - self.prior_alpha) * cur + self.prior_alpha * obs
                for cur, obs in zip(self._current_priors, observed)
            ]
        )

    def _bounded_step(
        self, field_key: str, current: float, target: float, frame: int
    ) -> float:
        state = self._field_state.setdefault(
            field_key, {"last_sign": 0, "reversals": 0, "freeze_until": -1}
        )
        if frame < int(state["freeze_until"]):
            return current

        diff = target - current
        if abs(diff) <= 1e-9:
            return current
        max_step = max(abs(current) * 0.10, 1e-4)
        bounded = current + _clamp(diff, -max_step, max_step)
        sign = 1 if bounded > current else -1
        last_sign = int(state["last_sign"])
        if last_sign != 0 and sign != last_sign:
            state["reversals"] = int(state["reversals"]) + 1
        else:
            state["reversals"] = 1
        if int(state["reversals"]) >= 3:
            state["freeze_until"] = frame + self.field_freeze_frames
            state["last_sign"] = 0
            state["reversals"] = 0
            return current
        state["last_sign"] = sign
        return bounded

    def _target_diag_strength(
        self,
        avg_entropy: float,
        dominant_duration: int,
        telemetry_stats: Optional[Dict[str, Any]],
    ) -> float:
        diag = 0.98 - 0.23 * avg_entropy
        if dominant_duration >= 30 and avg_entropy < 0.35:
            diag += 0.03
        if telemetry_stats is not None:
            support_ratio = float(telemetry_stats["support_ratio"])
            clutter_ratio = float(telemetry_stats["clutter_ratio"])
            diag += 0.04 * (support_ratio - clutter_ratio)
            if clutter_ratio > 0.35:
                diag += 0.01
            if support_ratio < 0.50:
                diag -= 0.03
        return _clamp(diag, self.diag_min, self.diag_max)

    def _prior_bounds(self) -> List[Tuple[float, float]]:
        if not self.use_scene_prior_bounds:
            return [(0.05, 0.95) for _ in self.mode_ids]
        if self.mode_ids == [1, 2]:
            if self.target_type == "person":
                return [(0.35, 0.80), (0.20, 0.65)]
            if self.target_type == "biker":
                return [(0.15, 0.45), (0.55, 0.85)]
        if self.mode_ids == [0, 2] and self.target_type == "car":
            return [(0.45, 0.85), (0.15, 0.55)]
        return [(0.0, 1.0) for _ in self.mode_ids]

    def _bounded_priors(self, values: List[float]) -> List[float]:
        bounds = self._prior_bounds()
        out = _normalize(values)
        for _ in range(3):
            out = [
                _clamp(out[idx], bounds[idx][0], bounds[idx][1])
                for idx in range(len(out))
            ]
            out = _normalize(out)
        return out

    def _telemetry_mode_weights(
        self, telemetry_stats: Optional[Dict[str, Any]]
    ) -> Optional[List[float]]:
        if telemetry_stats is None:
            return None
        weights = telemetry_stats.get("mode_weights")
        if not isinstance(weights, list) or len(weights) != len(self.mode_ids):
            return None
        return _normalize([float(v) for v in weights])

    def _propose_params(
        self,
        mode_id: int,
        stats: Dict[str, Any],
        frame: int,
        avg_entropy: float,
    ) -> Dict[str, float]:
        current = dict(self._current_params[mode_id])
        target = dict(current)
        weight = float(stats["weights"][self.mode_ids.index(mode_id)])
        speed_mean = float(stats["speed_mean"][mode_id])
        speed_var = float(stats["speed_var"][mode_id])
        spread = float(stats["spread"][mode_id])

        if mode_id == 0:
            if weight > 0.45 and speed_mean < 0.10:
                target["survival_prob"] *= 1.02
                target["birth_rate"] *= 0.95
            elif weight < 0.10:
                target["birth_rate"] *= 0.90
                target["survival_prob"] *= 0.99
        elif mode_id == 1:
            if spread > 1.0 and speed_var > 0.02:
                target["cov_xx"] *= 1.05
                target["cov_yy"] *= 1.05
                target["survival_dist"] *= 1.05
            elif weight > 0.35 and avg_entropy < 0.40:
                target["cov_xx"] *= 0.95
                target["cov_yy"] *= 0.95
                target["survival_dist"] *= 0.98
            if weight < 0.10:
                target["birth_rate"] *= 0.95
        elif mode_id == 2:
            if speed_mean > 0.30 and speed_var < 0.02:
                target["cov_xx"] *= 0.95
                target["cov_yy"] *= 0.95
                target["cov_vxvx"] *= 0.95
                target["cov_vyvy"] *= 0.95
            elif speed_var > 0.05:
                target["cov_xx"] *= 1.03
                target["cov_yy"] *= 1.03
                target["cov_vxvx"] *= 1.05
                target["cov_vyvy"] *= 1.05
            if weight < 0.10:
                target["birth_rate"] *= 0.95

        for field in list(target.keys()):
            target[field] = self._bounded_step(
                f"{mode_id}:{field}", current[field], target[field], frame
            )
        return self._sanitize_params(mode_id, target)

    def _apply_telemetry_adjustments(
        self,
        mode_id: int,
        params: Dict[str, float],
        telemetry_stats: Optional[Dict[str, Any]],
        action: ActionSpec,
    ) -> Dict[str, float]:
        if telemetry_stats is None:
            return dict(params)

        out = dict(params)
        support_ratio = float(telemetry_stats["support_ratio"])
        clutter_ratio = float(telemetry_stats["clutter_ratio"])
        particle_pressure = float(telemetry_stats["particle_pressure"])
        removed_ratio = float(telemetry_stats["predict_removed_ratio"])

        birth_scale = 1.0 - 0.35 * clutter_ratio - 0.20 * particle_pressure
        if birth_scale < 1.0:
            out["birth_rate"] *= max(0.55, birth_scale)

        if support_ratio < 0.55:
            if action.preferred_mode == mode_id:
                out["cov_xx"] *= 1.03
                out["cov_yy"] *= 1.03
                out["survival_dist"] *= 1.02
            elif clutter_ratio > 0.25:
                out["birth_rate"] *= 0.92

        if removed_ratio > 0.18 and support_ratio < 0.65:
            out["survival_prob"] *= 0.998
            out["cov_xx"] *= 1.02
            out["cov_yy"] *= 1.02

        if particle_pressure > 0.0:
            out["birth_rate"] *= max(0.55, 1.0 - 0.25 * particle_pressure)

        return out

    def _apply_action_to_params(
        self, mode_id: int, params: Dict[str, float], action: ActionSpec
    ) -> Dict[str, float]:
        out = dict(params)
        cov_scale = float(action.cov_scale_by_mode.get(mode_id, 1.0))
        if abs(cov_scale - 1.0) > 1e-9:
            out["cov_xx"] *= cov_scale
            out["cov_yy"] *= cov_scale
            if mode_id == 2:
                out["cov_vxvx"] *= cov_scale
                out["cov_vyvy"] *= cov_scale
        birth_scale = float(action.birth_scale_by_mode.get(mode_id, 1.0))
        survival_scale = float(action.survival_scale_by_mode.get(mode_id, 1.0))
        out["birth_rate"] *= birth_scale
        out["survival_prob"] *= survival_scale
        return out

    def _aggregate_particle_window(self, frame: int) -> Optional[Dict[str, Any]]:
        valid = [
            item
            for item in self._history
            if item.get("entropy") is not None and int(item.get("frame", -1)) <= frame
        ]
        if not valid:
            return None
        tail = valid[-self.window_size :]
        count = float(len(tail))
        weights = [0.0 for _ in self.mode_ids]
        speed_mean = {mode_id: 0.0 for mode_id in self.mode_ids}
        speed_var = {mode_id: 0.0 for mode_id in self.mode_ids}
        spread = {mode_id: 0.0 for mode_id in self.mode_ids}
        entropy = 0.0
        total_weight = 0.0
        particle_count = 0.0
        for item in tail:
            entropy += float(item["entropy"])
            total_weight += float(item["total_weight"])
            particle_count += float(item["particle_count"])
            for idx, mode_id in enumerate(self.mode_ids):
                weights[idx] += float(item["weights"][idx])
                speed_mean[mode_id] += float(item["speed_mean"][mode_id])
                speed_var[mode_id] += float(item["speed_var"][mode_id])
                spread[mode_id] += float(item["spread"][mode_id])
        entropy /= count
        total_weight /= count
        particle_count /= count
        for idx in range(len(weights)):
            weights[idx] /= count
        for mode_id in self.mode_ids:
            speed_mean[mode_id] /= count
            speed_var[mode_id] /= count
            spread[mode_id] /= count
        return {
            "weights": _normalize(weights),
            "entropy": entropy,
            "total_weight": total_weight,
            "particle_count": particle_count,
            "speed_mean": speed_mean,
            "speed_var": speed_var,
            "spread": spread,
            "dominant_mode": self._dominant_history[-1] if self._dominant_history else None,
        }

    def _aggregate_telemetry_window(self, frame: int) -> Optional[Dict[str, Any]]:
        valid = [
            item
            for item in self._telemetry_history
            if int(item.get("frame", -1)) < frame
        ]
        if not valid:
            return None
        tail = valid[-self.telemetry_window :]
        count = float(len(tail))
        aggregated = {
            "support_ratio": 0.0,
            "clutter_ratio": 0.0,
            "prior_birth_ratio": 0.0,
            "measurement_birth_ratio": 0.0,
            "predict_removed_ratio": 0.0,
            "particle_pressure": 0.0,
            "post_particle_count": 0.0,
            "post_total_weight": 0.0,
            "mode_weights": [0.0 for _ in self.mode_ids],
        }
        for item in tail:
            aggregated["support_ratio"] += float(item["support_ratio"])
            aggregated["clutter_ratio"] += float(item["clutter_ratio"])
            aggregated["prior_birth_ratio"] += float(item["prior_birth_ratio"])
            aggregated["measurement_birth_ratio"] += float(item["measurement_birth_ratio"])
            aggregated["predict_removed_ratio"] += float(item["predict_removed_ratio"])
            aggregated["particle_pressure"] += float(item["particle_pressure"])
            aggregated["post_particle_count"] += float(item["post_particle_count"])
            aggregated["post_total_weight"] += float(item["post_total_weight"])
            for idx, value in enumerate(item["mode_weights"]):
                aggregated["mode_weights"][idx] += float(value)
        for key in [
            "support_ratio",
            "clutter_ratio",
            "prior_birth_ratio",
            "measurement_birth_ratio",
            "predict_removed_ratio",
            "particle_pressure",
            "post_particle_count",
            "post_total_weight",
        ]:
            aggregated[key] /= count
        aggregated["mode_weights"] = _normalize(
            [value / count for value in aggregated["mode_weights"]]
        )
        return aggregated

    def _compute_reward(
        self,
        particle_stats: Dict[str, Any],
        telemetry_stats: Optional[Dict[str, Any]],
    ) -> Optional[float]:
        entropy = float(particle_stats["entropy"])
        if telemetry_stats is None:
            return -self.reward_entropy_weight * entropy
        return (
            self.reward_support_weight * float(telemetry_stats["support_ratio"])
            - self.reward_clutter_weight * float(telemetry_stats["clutter_ratio"])
            - self.reward_birth_weight
            * (
                float(telemetry_stats["prior_birth_ratio"])
                + float(telemetry_stats["measurement_birth_ratio"])
            )
            - self.reward_removed_weight
            * float(telemetry_stats["predict_removed_ratio"])
            - self.reward_entropy_weight * entropy
            - self.reward_particle_weight * float(telemetry_stats["particle_pressure"])
        )

    def _heuristic_bonus(
        self,
        action: ActionSpec,
        particle_stats: Dict[str, Any],
        telemetry_stats: Optional[Dict[str, Any]],
    ) -> float:
        bonus = 0.0
        entropy = float(particle_stats["entropy"])
        weights = particle_stats["weights"]
        if telemetry_stats is None:
            if action.name == "hold":
                return 0.05
            if entropy > 0.65 and action.name == "expand":
                return 0.10
            return 0.0

        support_ratio = float(telemetry_stats["support_ratio"])
        clutter_ratio = float(telemetry_stats["clutter_ratio"])
        particle_pressure = float(telemetry_stats["particle_pressure"])
        mode_weights = self._telemetry_mode_weights(telemetry_stats) or weights

        if action.name == "hold":
            bonus += 0.03
        if clutter_ratio > 0.35 or particle_pressure > 0.10:
            if action.name in {"stabilize", "suppress_birth"}:
                bonus += 0.25
            if action.name == "expand":
                bonus -= 0.20
        if support_ratio < 0.55 and entropy > 0.55 and action.name == "expand":
            bonus += 0.18
        if support_ratio > 0.85 and clutter_ratio < 0.10:
            if action.name == "hold":
                bonus += 0.12
            if action.name in {"stabilize", "suppress_birth", "bias_first", "bias_second"}:
                bonus -= 0.08

        if self.target_type == "person" and self.mode_ids == [1, 2]:
            if mode_weights[0] < 0.55 and action.name == "bias_first":
                bonus += 0.16
            if clutter_ratio > 0.30 and action.name == "suppress_birth":
                bonus += 0.08
        elif self.target_type == "biker" and self.mode_ids == [1, 2]:
            if mode_weights[1] < 0.68 and action.name == "bias_second":
                bonus += 0.12
            if support_ratio < 0.60 and action.name == "bias_second":
                bonus += 0.06
        elif self.target_type == "car" and self.mode_ids == [0, 2]:
            if mode_weights[0] < 0.72 and action.name == "bias_first":
                bonus += 0.24
            if support_ratio > 0.85 and mode_weights[0] > 0.82 and action.name == "bias_second":
                bonus += 0.08

        return bonus

    def _should_force_hold(
        self,
        particle_stats: Dict[str, Any],
        telemetry_stats: Optional[Dict[str, Any]],
    ) -> bool:
        if telemetry_stats is None:
            return False

        support_ratio = float(telemetry_stats["support_ratio"])
        clutter_ratio = float(telemetry_stats["clutter_ratio"])
        particle_pressure = float(telemetry_stats["particle_pressure"])
        entropy = float(particle_stats["entropy"])

        # If the tracker is already well-explained by measurements and clutter is low,
        # extra action-level biasing tends to perturb a good solution more than help it.
        if support_ratio >= 0.95 and clutter_ratio <= 0.05:
            return True
        if support_ratio >= 0.90 and clutter_ratio <= 0.10 and entropy <= 0.55:
            return True
        return False

    def _maybe_record_action_reward(self, frame: int, reward: Optional[float]) -> None:
        if reward is None or self._pending_action_eval is None:
            return
        pending_frame = int(self._pending_action_eval.get("frame", -1))
        if frame <= pending_frame:
            return
        arm_name = str(self._pending_action_eval.get("name", "hold"))
        baseline_reward = float(self._pending_action_eval.get("baseline_reward", 0.0))
        reward_delta = reward - baseline_reward
        stats = self._action_stats[arm_name]
        count = int(stats["count"]) + 1
        value = float(stats["value"])
        value += (reward_delta - value) / float(count)
        stats["count"] = float(count)
        stats["value"] = value
        self._pending_action_eval = None

    def _select_action(
        self,
        frame: int,
        particle_stats: Dict[str, Any],
        telemetry_stats: Optional[Dict[str, Any]],
        reward: Optional[float],
    ) -> ActionSpec:
        if self.learning_mode == "rule":
            self._last_action_name = "hold"
            return self._actions["hold"]

        self._maybe_record_action_reward(frame, reward)

        if self._should_force_hold(particle_stats, telemetry_stats):
            self._pending_action_eval = None
            if reward is not None:
                self._pending_action_eval = {
                    "name": "hold",
                    "baseline_reward": reward,
                    "frame": frame,
                }
            self._last_action_name = "hold"
            self._last_action_frame = frame
            return self._actions["hold"]

        if (
            self._last_action_name != "hold"
            and self._last_action_frame is not None
            and (frame - self._last_action_frame) <= max(1, self.action_hold_frames)
            and self._last_action_name in self._actions
        ):
            held_name = self._last_action_name
            self._pending_action_eval = None
            if reward is not None:
                self._pending_action_eval = {
                    "name": held_name,
                    "baseline_reward": reward,
                    "frame": frame,
                }
            return self._actions[held_name]

        total_trials = sum(int(v["count"]) for v in self._action_stats.values())

        best_name = "hold"
        best_score = -1e18
        for name, action in self._actions.items():
            arm_stats = self._action_stats[name]
            count = int(arm_stats["count"])
            value = float(arm_stats["value"])
            if count < self.bandit_min_observations:
                exploration = self.bandit_exploration_weight
            else:
                exploration = self.bandit_exploration_weight * math.sqrt(
                    math.log(float(total_trials) + 2.0) / float(count + 1)
                )
            score = value + exploration
            if self.learning_mode == "hybrid":
                score += self._heuristic_bonus(action, particle_stats, telemetry_stats)
            if score > best_score:
                best_score = score
                best_name = name

        self._pending_action_eval = None
        if reward is not None:
            self._pending_action_eval = {
                "name": best_name,
                "baseline_reward": reward,
                "frame": frame,
            }
        self._last_action_name = best_name
        self._last_action_frame = frame
        return self._actions[best_name]

    def _apply_action_to_priors(
        self, priors: List[float], action: ActionSpec
    ) -> List[float]:
        adjusted = list(priors)
        for idx, mode_id in enumerate(self.mode_ids):
            adjusted[idx] += float(action.prior_delta_by_mode.get(mode_id, 0.0))
        return self._bounded_priors(adjusted)

    def _compose_observed_weights(
        self,
        particle_stats: Dict[str, Any],
        telemetry_stats: Optional[Dict[str, Any]],
    ) -> List[float]:
        particle_weights = [float(v) for v in particle_stats["weights"]]
        telemetry_weights = self._telemetry_mode_weights(telemetry_stats)
        if telemetry_weights is None:
            return _normalize(particle_weights)
        return _normalize(
            [
                0.5 * particle_weights[idx] + 0.5 * telemetry_weights[idx]
                for idx in range(len(self.mode_ids))
            ]
        )

    def _apply_updates(
        self,
        frame: int,
        priors: List[float],
        diag_strength: float,
        particle_stats: Dict[str, Any],
        telemetry_stats: Optional[Dict[str, Any]],
        action: ActionSpec,
    ) -> Tuple[bool, str]:
        matrix = self._build_transition_matrix(diag_strength)
        transition_res = self._transition_srv(self.target_type, priors, matrix)
        if not bool(transition_res.success):
            return False, f"transition update failed: {transition_res.message}"
        self._current_priors = list(priors)

        if not self.update_mode_params:
            return True, f"updated_prior_transition_only:{action.name}"

        for mode_id in self.mode_ids:
            params = self._propose_params(
                mode_id, particle_stats, frame, float(particle_stats["entropy"])
            )
            params = self._apply_telemetry_adjustments(
                mode_id, params, telemetry_stats, action
            )
            params = self._apply_action_to_params(mode_id, params, action)
            params = self._sanitize_params(mode_id, params)
            res = self._params_srv(
                self.target_type,
                int(mode_id),
                params["cov_xx"],
                params["cov_xy"],
                params["cov_yy"],
                params["survival_prob"],
                params["survival_dist"],
                params["birth_rate"],
                params["cov_vxvx"],
                params["cov_vxvy"],
                params["cov_vyvy"],
            )
            if not bool(res.success):
                return False, f"mode_id={mode_id} params failed: {res.message}"
            self._current_params[mode_id] = params
        return True, f"updated:{action.name}"

    def _publish_reset(self, frame: int, reason: str, entropy: Optional[float]) -> None:
        payload = {
            "type": self.target_type,
            "frame": frame,
            "source": "posterior_adaptive_multimodel_controller",
            "signal": "reset",
            "reason": reason,
        }
        if entropy is not None:
            payload["entropy"] = entropy
        self._trigger_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))
        self._awaiting_reset = True
        self._last_reset_signal_frame = frame

    def _maybe_trigger_reset(self, frame: int, stats: Dict[str, Any]) -> bool:
        if not self.enable_reset:
            return False

        entropy = stats["entropy"]
        total_weight = stats["total_weight"]
        if entropy is None:
            if total_weight < self.min_total_weight:
                self._low_weight_streak += 1
            else:
                self._low_weight_streak = 0
            if self._low_weight_streak >= self.low_total_weight_frames:
                self._publish_reset(frame, "low_total_weight", None)
                return True
            return False

        if entropy > self.high_entropy_threshold:
            self._high_entropy_streak += 1
        else:
            self._high_entropy_streak = 0

        if total_weight < self.min_total_weight:
            self._low_weight_streak += 1
        else:
            self._low_weight_streak = 0

        flip_count = self._dominant_flip_count()
        cooldown_ok = (
            self._last_reset_signal_frame is None
            or (frame - self._last_reset_signal_frame) >= self.min_reset_interval_frames
        )
        if self._awaiting_reset or not cooldown_ok:
            return False
        if self._high_entropy_streak >= self.high_entropy_frames:
            self._publish_reset(frame, "high_entropy", entropy)
            return True
        if self._low_weight_streak >= self.low_total_weight_frames:
            self._publish_reset(frame, "low_total_weight", entropy)
            return True
        if flip_count >= self.dominant_flip_reset_threshold:
            self._publish_reset(frame, "dominant_mode_flip", entropy)
            return True
        if self._consecutive_update_failures >= self.max_update_failures:
            self._publish_reset(frame, "update_failures", entropy)
            return True
        return False

    def _on_phd(self, msg: ParticleArray) -> None:
        stats = self._compute_stats(msg)
        if stats is None:
            return
        frame = int(stats["frame"])
        if stats.get("entropy") is not None:
            self._history.append(stats)
            self._dominant_history.append(int(stats["dominant_mode"]))
        reset_triggered = self._maybe_trigger_reset(frame, stats)
        flip_count = self._dominant_flip_count()

        if (
            stats.get("entropy") is None
            or self._awaiting_reset
            or (frame % max(1, self.update_every_frames)) != 0
        ):
            self._log(
                frame=frame,
                entropy=stats.get("entropy"),
                support_ratio=None,
                clutter_ratio=None,
                reward=self._last_reward,
                action_name=self._last_action_name,
                priors=self._current_priors,
                diag_strength=None,
                dominant_mode=stats.get("dominant_mode"),
                flip_count=flip_count,
                reset_triggered=reset_triggered,
                update_ok=True,
                message="waiting" if self._awaiting_reset else "stable",
            )
            return

        particle_stats = self._aggregate_particle_window(frame)
        if particle_stats is None:
            self._log(
                frame=frame,
                entropy=stats.get("entropy"),
                support_ratio=None,
                clutter_ratio=None,
                reward=self._last_reward,
                action_name=self._last_action_name,
                priors=self._current_priors,
                diag_strength=None,
                dominant_mode=stats.get("dominant_mode"),
                flip_count=flip_count,
                reset_triggered=reset_triggered,
                update_ok=True,
                message="insufficient_window",
            )
            return

        telemetry_stats = self._aggregate_telemetry_window(frame)
        reward = self._compute_reward(particle_stats, telemetry_stats)
        action = self._select_action(frame, particle_stats, telemetry_stats, reward)
        observed_weights = self._compose_observed_weights(particle_stats, telemetry_stats)
        priors = self._apply_action_to_priors(self._blend_priors(observed_weights), action)
        diag_strength = self._target_diag_strength(
            float(particle_stats["entropy"]),
            self._dominant_duration(),
            telemetry_stats,
        )
        diag_strength = _clamp(
            diag_strength + float(action.diag_delta), self.diag_min, self.diag_max
        )
        ok, message = self._apply_updates(
            frame, priors, diag_strength, particle_stats, telemetry_stats, action
        )
        if ok:
            self._consecutive_update_failures = 0
        else:
            self._consecutive_update_failures += 1
        self._last_reward = reward
        support_ratio = None if telemetry_stats is None else float(telemetry_stats["support_ratio"])
        clutter_ratio = None if telemetry_stats is None else float(telemetry_stats["clutter_ratio"])
        self._log(
            frame=frame,
            entropy=stats.get("entropy"),
            support_ratio=support_ratio,
            clutter_ratio=clutter_ratio,
            reward=reward,
            action_name=action.name,
            priors=priors,
            diag_strength=diag_strength,
            dominant_mode=particle_stats.get("dominant_mode"),
            flip_count=flip_count,
            reset_triggered=reset_triggered,
            update_ok=ok,
            message=message,
        )


def main() -> None:
    rospy.init_node("posterior_adaptive_multimodel_controller")
    PosteriorAdaptiveMultiModelController()
    rospy.spin()


if __name__ == "__main__":
    main()
