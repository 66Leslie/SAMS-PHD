#!/usr/bin/env python3
import csv
import datetime
import json
import math
import os
from typing import Any, Dict, List, Optional

import rospy
from phd_msgs.srv import SetModeTransition, SetModeMotionParams
from std_msgs.msg import String


MODE_NAME_TO_ID = {"static": 0, "grw": 1, "cv": 2}
MODE_ID_TO_NAME = {v: k for k, v in MODE_NAME_TO_ID.items()}
EFFECTIVE_ACTIONS = {
    "descriptor_updated",
    "dry_run_switch",
    "same_as_current_skip",
    "switched",
    "loop_reuse_cached",
}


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


def _parse_float_list(raw: Any) -> List[float]:
    if isinstance(raw, list):
        items = raw
    else:
        text = str(raw).strip()
        if text.startswith("[") and text.endswith("]"):
            text = text[1:-1]
        items = text.split(",")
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


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def _safe_sqrt(value: float) -> float:
    return math.sqrt(max(1e-12, value))


class VLMMultiModelParamAdapter:
    def __init__(self) -> None:
        self.target_type = str(rospy.get_param("~type", "person")).strip()
        self.mode_ids = _parse_mode_ids(rospy.get_param("~mode_ids", "0,1,2"))
        self.decision_topic = str(rospy.get_param("~decision_topic", "/vlm/decision"))
        self.applied_topic = str(rospy.get_param("~applied_topic", "")).strip()
        self.transition_service = str(
            rospy.get_param("~transition_service", "/phd_filter/set_mode_transition")
        )
        self.params_service = str(
            rospy.get_param(
                "~params_service", "/phd_filter/set_mode_motion_params"
            )
        )
        self.apply_mode_params = bool(rospy.get_param("~apply_mode_params", True))
        self.confidence_threshold = float(
            rospy.get_param("~confidence_threshold", 0.0)
        )
        self.diag_strength_default = float(
            rospy.get_param("~diag_strength_default", 0.90)
        )
        self.diag_strength_min = float(
            rospy.get_param("~diag_strength_min", 0.70)
        )
        self.diag_strength_max = float(
            rospy.get_param("~diag_strength_max", 0.995)
        )
        self.survival_prob_min = float(
            rospy.get_param("~survival_prob_min", 0.50)
        )
        self.survival_prob_max = float(
            rospy.get_param("~survival_prob_max", 0.999)
        )
        self.birth_rate_max = float(rospy.get_param("~birth_rate_max", 0.10))
        self.preserve_birth_rate = bool(rospy.get_param("~preserve_birth_rate", False))
        self.cov_min = float(rospy.get_param("~cov_min", 1e-4))
        self.cov_max = float(rospy.get_param("~cov_max", 0.20))
        self.cov_correlation_limit = float(
            rospy.get_param("~cov_correlation_limit", 0.8)
        )
        self.field_blend_alpha = float(
            rospy.get_param("~field_blend_alpha", 0.20)
        )
        self.static_prior_cap = float(rospy.get_param("~static_prior_cap", 1.0))
        self.mode_min_priors = _parse_float_list(
            rospy.get_param("~mode_min_priors", [])
        )
        self.mode_max_priors = _parse_float_list(
            rospy.get_param("~mode_max_priors", [])
        )
        if len(self.mode_min_priors) != len(self.mode_ids):
            self.mode_min_priors = [0.0 for _ in self.mode_ids]
        if len(self.mode_max_priors) != len(self.mode_ids):
            self.mode_max_priors = [1.0 for _ in self.mode_ids]
        self.log_csv_path = os.path.expanduser(
            rospy.get_param("~log_csv", "~/.ros/vlm_multimodel_param_adapter.csv")
        )

        self._setup_log()
        rospy.loginfo("waiting for %s", self.transition_service)
        rospy.wait_for_service(self.transition_service)
        rospy.loginfo("waiting for %s", self.params_service)
        rospy.wait_for_service(self.params_service)
        self._transition_srv = rospy.ServiceProxy(
            self.transition_service, SetModeTransition
        )
        self._params_srv = rospy.ServiceProxy(self.params_service, SetModeMotionParams)
        self._applied_pub = None
        if self.applied_topic:
            self._applied_pub = rospy.Publisher(
                self.applied_topic, String, queue_size=50, latch=True
            )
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
                "trigger_source",
                "confidence",
                "mode_priors",
                "transition_matrix",
                "mode_params_json",
                "ok",
                "message",
            ]
        )
        self._log_f.flush()

    def _log(
        self,
        frame: int,
        trigger_source: str,
        confidence: float,
        priors: List[float],
        matrix: List[float],
        params_by_mode: Dict[int, Dict[str, float]],
        ok: bool,
        message: str,
    ) -> None:
        payload = {
            str(mode_id): params_by_mode.get(mode_id, {}) for mode_id in self.mode_ids
        }
        self._log_w.writerow(
            [
                f"{rospy.Time.now().to_sec():.9f}",
                frame,
                self.target_type,
                trigger_source,
                f"{confidence:.4f}",
                json.dumps(priors),
                json.dumps(matrix),
                json.dumps(payload, sort_keys=True),
                "1" if ok else "0",
                message,
            ]
        )
        self._log_f.flush()

    def _get_mode_ns(self, model_id: int) -> str:
        return f"/phd_filter/motion/{self.target_type}/mode_{model_id}"

    def _get_param(self, model_id: int, name: str, default: float) -> float:
        return float(rospy.get_param(f"{self._get_mode_ns(model_id)}/{name}", default))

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
        diag = _clamp(
            diag_strength, self.diag_strength_min, self.diag_strength_max
        )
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
    ) -> Dict[str, float]:
        xx = _clamp(xx, self.cov_min, self.cov_max)
        yy = _clamp(yy, self.cov_min, self.cov_max)
        xy_lim = self.cov_correlation_limit * _safe_sqrt(xx * yy)
        xy = _clamp(xy, -xy_lim, xy_lim)
        return {"cov_xx": xx, "cov_xy": xy, "cov_yy": yy}

    def _compile_mode_params(
        self, model_id: int, raw: Optional[Dict[str, Any]]
    ) -> Dict[str, float]:
        current = self._load_current_params(model_id)
        raw = raw or {}
        merged = dict(current)
        alpha = _clamp(self.field_blend_alpha, 0.0, 1.0)
        for key, value in raw.items():
            if key not in merged:
                continue
            merged[key] = (1.0 - alpha) * merged[key] + alpha * float(value)

        merged["survival_prob"] = _clamp(
            merged["survival_prob"],
            self.survival_prob_min,
            self.survival_prob_max,
        )
        if self.preserve_birth_rate:
            merged["birth_rate"] = current["birth_rate"]
        else:
            merged["birth_rate"] = _clamp(merged["birth_rate"], 0.0, self.birth_rate_max)
        merged["survival_dist"] = max(0.1, float(merged["survival_dist"]))

        pos_cov = self._clamp_cov_block(
            merged["cov_xx"], merged["cov_xy"], merged["cov_yy"]
        )
        merged.update(pos_cov)

        if model_id == 2:
            vel_cov = self._clamp_cov_block(
                merged["cov_vxvx"], merged["cov_vxvy"], merged["cov_vyvy"]
            )
            merged["cov_vxvx"] = vel_cov["cov_xx"]
            merged["cov_vxvy"] = vel_cov["cov_xy"]
            merged["cov_vyvy"] = vel_cov["cov_yy"]
        else:
            merged["cov_vxvx"] = current["cov_vxvx"]
            merged["cov_vxvy"] = current["cov_vxvy"]
            merged["cov_vyvy"] = current["cov_vyvy"]

        return merged

    def _expand_descriptor_priors(self, payload: Dict[str, Any]) -> List[float]:
        desc = payload.get("descriptor_payload", payload)
        priors = _parse_float_list(
            desc.get("initial_mode_priors", desc.get("prior", []))
        )
        if priors and len(priors) == len(self.mode_ids):
            return self._apply_prior_constraints(_normalize_probs(priors))

        active_modes = payload.get("active_modes", [])
        if desc is not payload:
            active_modes = desc.get("active_modes", active_modes)
        active_modes = [int(x) for x in active_modes]
        if priors and active_modes and len(priors) == len(active_modes):
            expanded = [0.0 for _ in self.mode_ids]
            for mode_id, prob in zip(active_modes, priors):
                if mode_id in self.mode_ids:
                    expanded[self.mode_ids.index(mode_id)] = float(prob)
            return self._apply_prior_constraints(_normalize_probs(expanded))

        return self._apply_prior_constraints(
            [1.0 / float(len(self.mode_ids)) for _ in self.mode_ids]
        )

    def _apply_prior_constraints(self, priors: List[float]) -> List[float]:
        priors = self._apply_box_constraints(priors)
        if 0 not in self.mode_ids:
            return priors
        cap = _clamp(self.static_prior_cap, 0.0, 1.0)
        idx_static = self.mode_ids.index(0)
        static_val = priors[idx_static]
        if static_val <= cap:
            return priors
        residual_before = max(1e-9, 1.0 - static_val)
        residual_after = max(0.0, 1.0 - cap)
        out = list(priors)
        out[idx_static] = cap
        for i in range(len(out)):
            if i == idx_static:
                continue
            out[i] = out[i] / residual_before * residual_after
        return self._apply_box_constraints(_normalize_probs(out))

    def _apply_box_constraints(self, priors: List[float]) -> List[float]:
        out = list(priors)
        mins = [max(0.0, float(v)) for v in self.mode_min_priors]
        maxs = [max(mn, float(mx)) for mn, mx in zip(mins, self.mode_max_priors)]
        if sum(mins) > 1.0 + 1e-9:
            mins = _normalize_probs(mins)
            maxs = [max(mn, mx) for mn, mx in zip(mins, maxs)]
        out = [_clamp(v, mn, mx) for v, mn, mx in zip(out, mins, maxs)]
        for _ in range(8):
            total = sum(out)
            if abs(total - 1.0) <= 1e-9:
                break
            if total < 1.0:
                deficit = 1.0 - total
                headroom = [mx - v for v, mx in zip(out, maxs)]
                room = sum(max(0.0, h) for h in headroom)
                if room <= 1e-12:
                    break
                for i in range(len(out)):
                    h = max(0.0, headroom[i])
                    if h <= 0.0:
                        continue
                    out[i] += deficit * h / room
            else:
                excess = total - 1.0
                reducible = [v - mn for v, mn in zip(out, mins)]
                room = sum(max(0.0, r) for r in reducible)
                if room <= 1e-12:
                    break
                for i in range(len(out)):
                    r = max(0.0, reducible[i])
                    if r <= 0.0:
                        continue
                    out[i] -= excess * r / room
            out = [_clamp(v, mn, mx) for v, mn, mx in zip(out, mins, maxs)]
        return _normalize_probs(out)

    def _extract_mode_params(
        self, payload: Dict[str, Any]
    ) -> Dict[int, Dict[str, Any]]:
        desc = payload.get("descriptor_payload", payload)
        raw = desc.get("mode_params", {})
        if not isinstance(raw, dict):
            return {}
        out: Dict[int, Dict[str, Any]] = {}
        for key, value in raw.items():
            if not isinstance(value, dict):
                continue
            mode_id: Optional[int] = None
            key_str = str(key).strip().lower()
            if key_str.isdigit():
                mode_id = int(key_str)
            elif key_str in MODE_NAME_TO_ID:
                mode_id = MODE_NAME_TO_ID[key_str]
            if mode_id is None or mode_id not in self.mode_ids:
                continue
            out[mode_id] = value
        return out

    def _compile_payload(
        self, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        desc = payload.get("descriptor_payload", payload)
        priors = self._expand_descriptor_priors(payload)
        diag_strength = float(
            desc.get("transition_diag_strength", self.diag_strength_default)
        )
        matrix = self._build_transition_matrix(diag_strength)
        if self.apply_mode_params:
            raw_mode_params = self._extract_mode_params(payload)
            params_by_mode = {
                mode_id: self._compile_mode_params(mode_id, raw_mode_params.get(mode_id))
                for mode_id in self.mode_ids
            }
        else:
            params_by_mode = {
                mode_id: self._load_current_params(mode_id) for mode_id in self.mode_ids
            }
        return {
            "priors": priors,
            "matrix": matrix,
            "params_by_mode": params_by_mode,
        }

    def _current_compiled_state(self) -> Dict[str, Any]:
        priors = _normalize_probs(
            _parse_float_list(
                rospy.get_param(
                    f"/phd_filter/motion/multimode/{self.target_type}/mode_priors",
                    [1.0 / float(len(self.mode_ids)) for _ in self.mode_ids],
                )
            )
        )
        matrix = _parse_float_list(
            rospy.get_param(
                f"/phd_filter/motion/multimode/{self.target_type}/transition_matrix",
                self._build_transition_matrix(self.diag_strength_default),
            )
        )
        params_by_mode = {
            mode_id: self._load_current_params(mode_id) for mode_id in self.mode_ids
        }
        return {"priors": priors, "matrix": matrix, "params_by_mode": params_by_mode}

    def _publish_applied(
        self,
        frame: int,
        trigger_source: str,
        confidence: float,
        compiled: Dict[str, Any],
        ok: bool,
        message: str,
    ) -> None:
        if self._applied_pub is None:
            return
        priors = list(compiled.get("priors", []))
        effective_model_id = None
        if priors:
            effective_model_id = self.mode_ids[
                max(range(len(priors)), key=lambda idx: priors[idx])
            ]
        payload = {
            "frame": int(frame),
            "type": self.target_type,
            "ok": bool(ok),
            "stage": "applied",
            "action": "updated" if ok else "apply_failed",
            "trigger_source": trigger_source,
            "confidence": float(confidence),
            "effective_model_id": effective_model_id,
            "mode_priors": priors,
            "transition_matrix": compiled.get("matrix", []),
            "message": str(message),
        }
        self._applied_pub.publish(
            String(data=json.dumps(payload, ensure_ascii=False, sort_keys=True))
        )

    def _apply_update(self, compiled: Dict[str, Any]) -> str:
        priors = compiled["priors"]
        matrix = compiled["matrix"]
        params_by_mode = compiled["params_by_mode"]

        res_transition = self._transition_srv(self.target_type, priors, matrix)
        if not bool(res_transition.success):
            raise RuntimeError(f"transition update failed: {res_transition.message}")

        if not self.apply_mode_params:
            return "updated_transition_only"

        for mode_id in self.mode_ids:
            p = params_by_mode[mode_id]
            res = self._params_srv(
                self.target_type,
                int(mode_id),
                p["cov_xx"],
                p["cov_xy"],
                p["cov_yy"],
                p["survival_prob"],
                p["survival_dist"],
                p["birth_rate"],
                p["cov_vxvx"],
                p["cov_vxvy"],
                p["cov_vyvy"],
            )
            if not bool(res.success):
                raise RuntimeError(
                    f"mode_id={mode_id} update failed: {res.message}"
                )
        return "updated"

    def _on_decision(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
        except Exception:
            return
        if str(payload.get("type", "")).strip() != self.target_type:
            return
        if not bool(payload.get("ok", False)):
            return
        if str(payload.get("action", "")).strip() not in EFFECTIVE_ACTIONS:
            return

        confidence = float(payload.get("confidence", 0.0))
        if confidence < self.confidence_threshold:
            return

        frame = int(payload.get("frame", -1))
        trigger_source = str(payload.get("trigger_source", "unknown"))
        try:
            compiled = self._compile_payload(payload)
            message = self._apply_update(compiled)
            ok = True
        except Exception as exc:
            rospy.logwarn(
                "vlm_multimodel_param_adapter failed type=%s frame=%d: %s",
                self.target_type,
                frame,
                exc,
            )
            compiled = self._current_compiled_state()
            message = str(exc)
            ok = False

        self._log(
            frame,
            trigger_source,
            confidence,
            compiled["priors"],
            compiled["matrix"],
            compiled["params_by_mode"],
            ok,
            message,
        )
        self._publish_applied(
            frame,
            trigger_source,
            confidence,
            compiled,
            ok,
            message,
        )


def main() -> None:
    rospy.init_node("vlm_multimodel_param_adapter")
    VLMMultiModelParamAdapter()
    rospy.spin()


if __name__ == "__main__":
    main()
