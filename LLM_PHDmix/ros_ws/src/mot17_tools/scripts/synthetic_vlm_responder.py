#!/usr/bin/env python3
"""Deterministic synthetic VLM responder for regime-switching & fault-injection studies.

Replaces external API calls on synthetic MOT sequences while preserving the exact ROS
message contract between `mode_entropy_monitor.py`, `vlm_mode_transition_adapter.py`,
and `mot17_publisher_multiclass.py`.

Supports two fault-injection modes:
  1. Deterministic scheduled faults (`~fault_schedule`), a semicolon-separated list of
     `<frame_lo>-<frame_hi>:<fault_kind>` rules (each fires at most once on the first
     trigger falling inside `[frame_lo, frame_hi]`), eliminating stochastic small-sample
     luck across S2 guardrail ablations.
     Supported `fault_kind` values:
       - `low_conf_inverted`        (conf=0.15 < kappa_min, inverted prior)
       - `high_conf_collapse_static`(conf=1.00, active=[0], excluded=[2], prior=[1.0])
       - `high_conf_collapse_cv`    (conf=1.00, active=[2], excluded=[0], prior=[1.0])
       - `schema_invalid_mode`      (conf=0.90, active=[9, 2], invalid mode id)
       - `malformed_json`           (raw unparseable JSON string)
  2. Legacy stochastic `~fault_rate` (used only when `~fault_schedule` is empty).
"""

import csv
import json
import os
import random
import threading
from typing import Any, Dict, List, Optional, Tuple

import rospy
from std_msgs.msg import Int32, String


def _parse_fault_schedule(raw: str) -> List[Dict[str, Any]]:
    rules: List[Dict[str, Any]] = []
    text = str(raw or "").strip()
    if not text:
        return rules
    for entry in text.split(";"):
        entry = entry.strip()
        if not entry or ":" not in entry:
            continue
        span, kind = entry.split(":", 1)
        span = span.strip()
        kind = kind.strip()
        if span.lower().startswith("f"):
            f_num = int(span[1:].strip())
            rules.append({"mode": "forced_frame", "frame": f_num, "kind": kind, "fired": False})
        elif span.lower().startswith("q"):
            q_num = int(span[1:].strip())
            rules.append({"mode": "query", "q": q_num, "kind": kind, "fired": False})
        elif "-" in span:
            lo_s, hi_s = span.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            rules.append({"mode": "frame", "lo": lo, "hi": hi, "kind": kind, "fired": False})
        else:
            lo = hi = int(span)
            rules.append({"mode": "frame", "lo": lo, "hi": hi, "kind": kind, "fired": False})
    return rules


class SyntheticVLMResponder:
    def __init__(self) -> None:
        self.target_type = str(rospy.get_param("~type", "car")).strip()
        self.frame_topic = str(rospy.get_param("~frame_topic", "/mot17/frame"))
        self.trigger_topic = str(rospy.get_param("~trigger_topic", "/vlm/trigger"))
        self.decision_topic = str(rospy.get_param("~decision_topic", "/vlm/decision"))
        self.bootstrap_only = bool(rospy.get_param("~bootstrap_only", False))
        self.latency_frames = max(0, int(rospy.get_param("~latency_frames", 60)))  # 2.0s @ 30fps
        self.fault_rate = max(0.0, min(1.0, float(rospy.get_param("~fault_rate", 0.0))))
        self.fault_seed = int(rospy.get_param("~fault_seed", 123))
        self.fault_schedule_raw = str(rospy.get_param("~fault_schedule", "")).strip()
        self.phase_c_static_prior = float(rospy.get_param("~phase_c_static_prior", 0.75))
        self.min_subscribers = max(0, int(rospy.get_param("~min_subscribers", 1)))
        self.log_csv_path = os.path.expanduser(
            str(rospy.get_param("~log_csv", "/tmp/synthetic_vlm_responder.csv"))
        )

        self._fault_rules = _parse_fault_schedule(self.fault_schedule_raw)
        self._rng = random.Random(self.fault_seed)
        self._lock = threading.Lock()
        self._current_frame = 0
        self._pending: List[Dict[str, Any]] = []
        self._busy = False
        self._query_idx = 0
        self._queued_query_idx = 0

        self._setup_log()
        self.pub_decision = rospy.Publisher(self.decision_topic, String, queue_size=50, latch=True)
        rospy.Subscriber(self.frame_topic, Int32, self._on_frame, queue_size=200)
        rospy.Subscriber(self.trigger_topic, String, self._on_trigger, queue_size=50)
        rospy.Timer(rospy.Duration(1.0), self._bootstrap_once, oneshot=True)

    def _setup_log(self) -> None:
        os.makedirs(os.path.dirname(self.log_csv_path), exist_ok=True)
        self._f = open(self.log_csv_path, "w", newline="", encoding="utf-8")
        self._w = csv.writer(self._f)
        self._w.writerow(
            [
                "query_idx",
                "trigger_frame",
                "deliver_frame",
                "trigger_signal",
                "fault_kind",
                "confidence",
                "active_modes",
                "excluded_modes",
                "prior",
                "ok",
            ]
        )
        self._f.flush()

    def _true_descriptor_for_frame(self, frame: int) -> Dict[str, Any]:
        # Matches SYNTH-regime-switch-900-v2 phase schedule (16->20->16 cars)
        if frame <= 300:
            return {"active_modes": [0, 2], "excluded_modes": [], "prior": [0.96, 0.04], "confidence": 0.92, "phase": "A"}
        if frame <= 600:
            return {"active_modes": [0, 2], "excluded_modes": [], "prior": [0.10, 0.90], "confidence": 0.92, "phase": "B"}
        pc_s = max(0.05, min(0.95, self.phase_c_static_prior))
        return {
            "active_modes": [0, 2],
            "excluded_modes": [],
            "prior": [round(pc_s, 3), round(1.0 - pc_s, 3)],
            "confidence": 0.90,
            "phase": "C",
        }

    def _select_scheduled_fault(self, trigger_frame: int, q_num: int) -> Optional[str]:
        for rule in self._fault_rules:
            if rule["fired"]:
                continue
            if rule["mode"] == "query" and rule["q"] == q_num:
                rule["fired"] = True
                return str(rule["kind"])
            if rule["mode"] == "frame" and rule["lo"] <= trigger_frame <= rule["hi"]:
                rule["fired"] = True
                return str(rule["kind"])
        return None

    def _apply_fault(self, fault_kind: str, base: Dict[str, Any]) -> Tuple[List[int], List[int], List[float], float, bool]:
        if fault_kind == "low_conf_inverted":
            prior = [0.02, 0.98] if base["prior"][0] >= 0.5 else [0.98, 0.02]
            return [0, 2], [], prior, 0.25, True
        if fault_kind == "low_conf_inverted_025":
            prior = [0.02, 0.98] if base["prior"][0] >= 0.5 else [0.98, 0.02]
            return [0, 2], [], prior, 0.25, True
        if fault_kind == "high_conf_collapse_static":
            return [0], [2], [1.0], 1.00, True
        if fault_kind == "high_conf_collapse_cv":
            return [2], [0], [1.0], 1.00, True
        if fault_kind == "high_conf_mode_collapse":
            if base["prior"][0] >= 0.5:
                return [0], [2], [1.0], 1.00, True
            return [2], [0], [1.0], 1.00, True
        if fault_kind == "schema_invalid_mode":
            return [9, 2], [], [0.9, 0.1], 0.90, True
        if fault_kind == "malformed_json":
            return [], [], [], 0.0, False
        return list(base["active_modes"]), list(base["excluded_modes"]), list(base["prior"]), float(base["confidence"]), True

    def _build_descriptor(self, trigger_frame: int, signal: str, allow_fault: bool, q_num: int) -> Dict[str, Any]:
        base = self._true_descriptor_for_frame(trigger_frame)
        fault_kind = "none"
        active_modes = list(base["active_modes"])
        excluded_modes = list(base["excluded_modes"])
        prior = list(base["prior"])
        conf = float(base["confidence"])
        ok = True

        if allow_fault:
            if self._fault_rules:
                chosen = self._select_scheduled_fault(trigger_frame, q_num)
                if chosen:
                    fault_kind = chosen
                    active_modes, excluded_modes, prior, conf, ok = self._apply_fault(fault_kind, base)
            elif self.fault_rate > 0.0 and self._rng.random() < self.fault_rate:
                u = self._rng.random()
                if u < 0.50:
                    fault_kind = "low_conf_inverted"
                elif u < 0.80:
                    fault_kind = "high_conf_mode_collapse"
                else:
                    fault_kind = "schema_invalid_mode"
                active_modes, excluded_modes, prior, conf, ok = self._apply_fault(fault_kind, base)

        if fault_kind == "malformed_json":
            return {
                "_raw_malformed": "{invalid_json: [0, 2",
                "fault_kind": fault_kind,
                "confidence": 0.0,
                "active_modes": [],
                "excluded_modes": [],
                "prior": [],
                "ok": False,
            }

        dom_idx = max(range(len(prior)), key=lambda i: prior[i])
        dom_mode = active_modes[dom_idx]
        payload = {
            "frame": int(trigger_frame),
            "type": self.target_type,
            "action": "descriptor_updated",
            "ok": ok,
            "message": f"synthetic:{fault_kind}",
            "trigger_source": signal,
            "response_mode": "mode_descriptor",
            "effective_model_id": dom_mode,
            "model_id": dom_mode,
            "confidence": conf,
            "active_modes": active_modes,
            "excluded_modes": excluded_modes,
            "prior": prior,
            "fault_kind": fault_kind,
            "reason": f"synthetic phase={base['phase']} fault={fault_kind}",
        }
        return payload

    def _emit_payload(self, payload: Dict[str, Any], trigger_frame: int, deliver_frame: int, signal: str) -> None:
        self._query_idx += 1
        self._w.writerow(
            [
                self._query_idx,
                trigger_frame,
                deliver_frame,
                signal,
                payload.get("fault_kind", "none"),
                f"{payload['confidence']:.3f}",
                json.dumps(payload["active_modes"]),
                json.dumps(payload["excluded_modes"]),
                json.dumps(payload["prior"]),
                "1" if payload["ok"] else "0",
            ]
        )
        self._f.flush()
        if "_raw_malformed" in payload:
            self.pub_decision.publish(String(data=str(payload["_raw_malformed"])))
        else:
            self.pub_decision.publish(String(data=json.dumps(payload, ensure_ascii=False)))

    def _bootstrap_once(self, _ev: Any) -> None:
        deadline = rospy.Time.now().to_sec() + 10.0
        while not rospy.is_shutdown() and self.pub_decision.get_num_connections() < self.min_subscribers:
            if rospy.Time.now().to_sec() >= deadline:
                break
            rospy.sleep(0.1)
        with self._lock:
            self._queued_query_idx += 1
            q_num = self._queued_query_idx
        payload = self._build_descriptor(1, "bootstrap", allow_fault=False, q_num=q_num)
        self._emit_payload(payload, 1, 1, "bootstrap")
        rospy.loginfo("synthetic_vlm_responder published bootstrap frame=1 prior=%s", payload["prior"])

    def _on_trigger(self, msg: String) -> None:
        if self.bootstrap_only:
            return
        try:
            trig = json.loads(msg.data)
        except Exception:
            return
        if str(trig.get("type", "")).strip() != self.target_type:
            return
        signal = str(trig.get("signal", "external"))
        frame = int(trig.get("frame", self._current_frame))
        if frame <= 1:
            return
        with self._lock:
            if self._busy:
                return
            self._busy = True
            self._queued_query_idx += 1
            q_num = self._queued_query_idx
            deliver_frame = frame + self.latency_frames
            payload = self._build_descriptor(frame, signal, allow_fault=True, q_num=q_num)
            self._pending.append(
                {
                    "trigger_frame": frame,
                    "deliver_frame": deliver_frame,
                    "signal": signal,
                    "payload": payload,
                }
            )
        rospy.loginfo(
            "synthetic_vlm_responder queued trigger signal=%s frame=%d -> deliver_frame=%d fault=%s",
            signal,
            frame,
            deliver_frame,
            payload["fault_kind"],
        )

    def _on_frame(self, msg: Int32) -> None:
        frame = int(msg.data)
        to_deliver: List[Dict[str, Any]] = []
        forced_deliver: List[Dict[str, Any]] = []
        with self._lock:
            self._current_frame = frame
            remaining: List[Dict[str, Any]] = []
            for item in self._pending:
                if frame >= int(item["deliver_frame"]):
                    to_deliver.append(item)
                else:
                    remaining.append(item)
            self._pending = remaining
            if to_deliver and not self._pending:
                self._busy = False
            for rule in self._fault_rules:
                if rule["mode"] == "forced_frame" and not rule["fired"] and frame >= int(rule["frame"]):
                    rule["fired"] = True
                    base = self._true_descriptor_for_frame(frame)
                    fk = str(rule["kind"])
                    am, em, pr, cf, ok = self._apply_fault(fk, base)
                    if fk == "malformed_json":
                        p = {
                            "_raw_malformed": "{invalid_json: [0, 2",
                            "fault_kind": fk,
                            "confidence": 0.0,
                            "active_modes": [],
                            "excluded_modes": [],
                            "prior": [],
                            "ok": False,
                        }
                    else:
                        dom_idx = max(range(len(pr)), key=lambda i: pr[i])
                        dom_mode = am[dom_idx]
                        p = {
                            "frame": int(frame),
                            "type": self.target_type,
                            "action": "descriptor_updated",
                            "ok": ok,
                            "message": f"synthetic:{fk}",
                            "trigger_source": "scheduled_fault",
                            "response_mode": "mode_descriptor",
                            "effective_model_id": dom_mode,
                            "model_id": dom_mode,
                            "confidence": cf,
                            "active_modes": am,
                            "excluded_modes": em,
                            "prior": pr,
                            "fault_kind": fk,
                            "reason": f"synthetic forced_frame={frame} fault={fk}",
                        }
                    forced_deliver.append({"trigger_frame": frame, "signal": "scheduled_fault", "payload": p})
        for item in to_deliver:
            p = dict(item["payload"])
            if "_raw_malformed" not in p:
                p["frame"] = frame
            self._emit_payload(p, int(item["trigger_frame"]), frame, str(item["signal"]))
        for item in forced_deliver:
            self._emit_payload(dict(item["payload"]), int(item["trigger_frame"]), frame, str(item["signal"]))


def main() -> None:
    rospy.init_node("synthetic_vlm_responder")
    SyntheticVLMResponder()
    rospy.spin()


if __name__ == "__main__":
    main()
