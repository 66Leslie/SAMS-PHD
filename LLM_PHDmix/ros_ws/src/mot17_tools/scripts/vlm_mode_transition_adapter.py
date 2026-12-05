#!/usr/bin/env python3
import csv
import datetime
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import rospy
from phd_msgs.srv import SetModeTransition
from std_msgs.msg import String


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
    if len(out) < 2:
        raise ValueError("mode_ids must contain at least two entries")
    return out


def _parse_int_list(raw: Any) -> List[int]:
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


def _parse_float_list(raw: Any) -> List[float]:
    if isinstance(raw, list):
        items = raw
    else:
        items = str(raw).split(",")
    out: List[float] = []
    for item in items:
        item = str(item).strip()
        if not item:
            continue
        out.append(float(item))
    return out


def _normalize_probs(values: List[float]) -> List[float]:
    if not values:
        return []
    clipped = [max(0.0, float(v)) for v in values]
    total = sum(clipped)
    if total <= 0.0:
        return [1.0 / float(len(clipped)) for _ in clipped]
    return [v / total for v in clipped]


def _mix_vectors(a: List[float], b: List[float], alpha: float) -> List[float]:
    return [(1.0 - alpha) * x + alpha * y for x, y in zip(a, b)]


class VLMModeTransitionAdapter:
    def __init__(self) -> None:
        self.target_type = str(rospy.get_param("~type", "car"))
        self.mode_ids = _parse_mode_ids(rospy.get_param("~mode_ids", "0,2"))
        self.decision_topic = str(rospy.get_param("~decision_topic", "/vlm/decision"))
        self.applied_topic = str(rospy.get_param("~applied_topic", "")).strip()
        self.service_name = str(
            rospy.get_param("~service", "/phd_filter/set_mode_transition")
        )
        self.confidence_threshold = float(
            rospy.get_param("~confidence_threshold", 0.0)
        )
        self.neutral_mode_priors = _parse_float_list(
            rospy.get_param("~neutral_mode_priors", [])
        )
        if len(self.neutral_mode_priors) != len(self.mode_ids):
            self.neutral_mode_priors = [
                1.0 / float(len(self.mode_ids)) for _ in self.mode_ids
            ]
        else:
            self.neutral_mode_priors = _normalize_probs(self.neutral_mode_priors)

        self.neutral_stay_prob = float(
            rospy.get_param("~neutral_stay_prob", 0.97)
        )
        self.guided_stay_prob = float(rospy.get_param("~guided_stay_prob", 0.995))
        self.guided_stay_prob_min = float(
            rospy.get_param("~guided_stay_prob_min", 0.90)
        )
        self.excluded_stay_prob = float(
            rospy.get_param("~excluded_stay_prob", 0.10)
        )
        self.descriptor_prior_gamma_base = float(
            rospy.get_param("~descriptor_prior_gamma_base", 1.0)
        )
        self.descriptor_prior_gamma_scale = float(
            rospy.get_param("~descriptor_prior_gamma_scale", 0.0)
        )
        self.baseline_anchor_alpha = float(
            rospy.get_param("~baseline_anchor_alpha", 0.0)
        )
        self.legacy_primary_prob = float(
            rospy.get_param("~legacy_primary_prob", 0.95)
        )
        self.suppressed_mode_prob = float(
            rospy.get_param("~suppressed_mode_prob", 1e-3)
        )
        self.log_csv_path = os.path.expanduser(
            rospy.get_param("~log_csv", "~/.ros/vlm_mode_transition_adapter.csv")
        )

        self._setup_log()
        rospy.loginfo("waiting for %s", self.service_name)
        rospy.wait_for_service(self.service_name)
        self._srv = rospy.ServiceProxy(self.service_name, SetModeTransition)
        self._applied_pub = None
        if self.applied_topic:
            self._applied_pub = rospy.Publisher(
                self.applied_topic, String, queue_size=50, latch=True
            )
        self._baseline_guided_priors: Optional[List[float]] = None
        rospy.Subscriber(self.decision_topic, String, self._on_decision, queue_size=50)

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
                "decision_model_id",
                "confidence",
                "mode_priors",
                "transition_matrix",
                "ok",
                "message",
            ]
        )
        self._log_f.flush()

    def _log(
        self,
        frame: int,
        model_id: Optional[int],
        confidence: float,
        priors: List[float],
        matrix: List[float],
        ok: bool,
        message: str,
    ) -> None:
        self._log_w.writerow(
            [
                f"{rospy.Time.now().to_sec():.9f}",
                frame,
                self.target_type,
                "" if model_id is None else model_id,
                f"{confidence:.4f}",
                json.dumps(priors),
                json.dumps(matrix),
                "1" if ok else "0",
                message,
            ]
        )
        self._log_f.flush()

    def _build_neutral_matrix(self) -> List[float]:
        n = len(self.mode_ids)
        if n == 1:
            return [1.0]
        off = (1.0 - self.neutral_stay_prob) / float(n - 1)
        matrix: List[float] = []
        for i in range(n):
            for j in range(n):
                matrix.append(self.neutral_stay_prob if i == j else off)
        return matrix

    def _build_guided_matrix(self, priors: List[float]) -> List[float]:
        n = len(self.mode_ids)
        if n == 1:
            return [1.0]
        matrix: List[float] = []
        active_stay_min = min(self.guided_stay_prob_min, self.guided_stay_prob)
        active_stay_max = max(self.guided_stay_prob_min, self.guided_stay_prob)
        suppressed_threshold = self.suppressed_mode_prob * 2.0
        for i in range(n):
            if priors[i] <= suppressed_threshold:
                stay = self.excluded_stay_prob
            else:
                # Continuous stay mapping gives directional bias even for
                # moderate priors such as [0.6, 0.4] instead of collapsing
                # both rows into the same near-diagonal matrix.
                stay = active_stay_min + (
                    active_stay_max - active_stay_min
                ) * priors[i]
            row = [0.0 for _ in range(n)]
            row[i] = stay
            other_mass = max(0.0, 1.0 - stay)
            other_priors = [priors[j] if j != i else 0.0 for j in range(n)]
            denom = sum(other_priors)
            if denom <= 0.0:
                row[i] = 1.0
            else:
                for j in range(n):
                    if j == i:
                        continue
                    row[j] = other_mass * other_priors[j] / denom
            matrix.extend(row)
        return matrix

    def _legacy_guided_prior(self, model_id: int) -> List[float]:
        n = len(self.mode_ids)
        if model_id not in self.mode_ids:
            raise RuntimeError(f"model_id={model_id} is outside mode_ids={self.mode_ids}")
        if n == 1:
            return [1.0]
        residual = max(0.0, 1.0 - self.legacy_primary_prob)
        other_share = residual / float(n - 1)
        guided = [other_share for _ in self.mode_ids]
        guided[self.mode_ids.index(model_id)] = self.legacy_primary_prob
        return _normalize_probs(guided)

    def _guided_prior_from_descriptor(self, payload: Dict[str, Any]) -> List[float]:
        active_modes = _parse_int_list(payload.get("active_modes", []))
        excluded_modes = _parse_int_list(payload.get("excluded_modes", []))
        active_prior = _parse_float_list(payload.get("prior", []))
        if len(active_modes) != len(active_prior):
            raise RuntimeError(
                "descriptor payload requires active_modes and prior with "
                "matching lengths"
            )
        if not active_modes:
            raise RuntimeError("descriptor payload must contain active_modes")

        allowed = set(self.mode_ids)
        for mode_id in active_modes + excluded_modes:
            if mode_id not in allowed:
                raise RuntimeError(
                    f"mode_id={mode_id} is outside mode_ids={self.mode_ids}"
                )

        active_prior = _normalize_probs(active_prior)
        guided = [self.suppressed_mode_prob for _ in self.mode_ids]
        for mode_id, prob in zip(active_modes, active_prior):
            guided[self.mode_ids.index(mode_id)] = prob
        for mode_id in excluded_modes:
            guided[self.mode_ids.index(mode_id)] = self.suppressed_mode_prob
        return _normalize_probs(guided)

    def _sharpen_descriptor_prior(
        self, priors: List[float], confidence: float
    ) -> List[float]:
        gamma = self.descriptor_prior_gamma_base + (
            self.descriptor_prior_gamma_scale * max(0.0, min(1.0, confidence))
        )
        gamma = max(1.0, gamma)
        if gamma <= 1.0:
            return _normalize_probs(priors)
        sharpened = [pow(max(1e-9, p), gamma) for p in priors]
        return _normalize_probs(sharpened)

    def _apply_baseline_anchor(self, priors: List[float]) -> List[float]:
        alpha = max(0.0, min(1.0, self.baseline_anchor_alpha))
        if self._baseline_guided_priors is None:
            self._baseline_guided_priors = list(priors)
            return priors
        if alpha <= 0.0:
            return priors
        blended = [
            (1.0 - alpha) * current + alpha * anchor
            for current, anchor in zip(priors, self._baseline_guided_priors)
        ]
        return _normalize_probs(blended)

    def _build_update(
        self,
        confidence: float,
        payload: Dict[str, Any],
    ) -> Tuple[Optional[int], List[float], List[float]]:
        conf = max(0.0, min(1.0, confidence))
        dominant_model_id: Optional[int] = None
        if "prior" in payload and "active_modes" in payload:
            guided_priors = self._guided_prior_from_descriptor(payload)
            guided_priors = self._sharpen_descriptor_prior(guided_priors, conf)
            guided_priors = self._apply_baseline_anchor(guided_priors)
            dominant_model_id = self.mode_ids[
                max(range(len(guided_priors)), key=lambda i: guided_priors[i])
            ]
        else:
            dominant_model_id = int(payload.get("model_id", -1))
            guided_priors = self._legacy_guided_prior(dominant_model_id)

        neutral_matrix = self._build_neutral_matrix()
        guided_matrix = self._build_guided_matrix(guided_priors)
        priors = _mix_vectors(self.neutral_mode_priors, guided_priors, conf)
        priors = _normalize_probs(priors)
        matrix = _mix_vectors(neutral_matrix, guided_matrix, conf)
        return dominant_model_id, priors, matrix

    def _decision_is_effective(self, payload: Dict[str, Any]) -> bool:
        if str(payload.get("type", "")).strip() != self.target_type:
            return False
        if not bool(payload.get("ok", False)):
            return False
        action = str(payload.get("action", "")).strip()
        return action in (
            "descriptor_updated",
            "dry_run_switch",
            "switched",
            "same_as_current_skip",
        )

    def _on_decision(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
        except Exception as exc:
            self._log(-1, None, 0.0, [], [], False, f"schema_json_parse_error: {exc}")
            return
        if not self._decision_is_effective(payload):
            return
        confidence = float(payload.get("confidence", 0.0))
        if confidence < self.confidence_threshold:
            self._log(
                int(payload.get("frame", -1)),
                None,
                confidence,
                [],
                [],
                False,
                f"below_confidence_threshold:{self.confidence_threshold:.3f}",
            )
            return

        try:
            model_id, priors, matrix = self._build_update(confidence, payload)
        except Exception as exc:
            self._log(
                int(payload.get("frame", -1)),
                None,
                confidence,
                [],
                [],
                False,
                f"build_update_error: {exc}",
            )
            return

        frame = int(payload.get("frame", -1))
        try:
            res = self._srv(self.target_type, priors, matrix)
            ok = bool(res.success)
            message = str(res.message)
        except Exception as exc:
            ok = False
            message = f"service_error: {exc}"
        self._log(frame, model_id, confidence, priors, matrix, ok, message)
        if self._applied_pub is not None:
            applied_payload = {
                "frame": frame,
                "type": self.target_type,
                "ok": bool(ok),
                "stage": "applied",
                "action": "updated" if ok else "apply_failed",
                "confidence": float(confidence),
                "effective_model_id": model_id,
                "mode_priors": priors,
                "transition_matrix": matrix,
                "message": str(message),
            }
            self._applied_pub.publish(
                String(data=json.dumps(applied_payload, ensure_ascii=False))
            )


def main() -> None:
    rospy.init_node("vlm_mode_transition_adapter")
    VLMModeTransitionAdapter()
    rospy.spin()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
