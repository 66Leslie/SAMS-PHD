#!/usr/bin/env python3
"""Offline deterministic multi-class VLM responder for real SDD nexus R1 & R2 experiments.

Uses ONLY locally archived real VLM decisions (no live cloud API calls) while preserving
the exact ROS topic contract with `mode_entropy_monitor.py`, `vlm_mode_transition_adapter.py`,
and `mot17_publisher_multiclass.py`.

Supports:
  - R1 (Runtime deterministic fault injection): fixed-frame rules `f<frame>:<type>:<fault_kind>`
    covering low-confidence inverted priors (`conf=0.15 < 0.30`), high-confidence extreme collapse
    (`conf=1.00`, `[0, 1]` / `[1, 0]`), invalid mode_id, and malformed JSON.
  - R2 (Bad Frame-1 initialization recovery): overrides Frame-1 `car` bootstrap prior to
    CV-dominant `[0.10, 0.90]` while all subsequent online refreshes return archived real `nexus`
    priors (with optional `bootstrap_only:=true` baseline).
"""

import ast
import csv
import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import rospy
from std_msgs.msg import Int32, String


def _extract_json(raw: str) -> Optional[Dict[str, Any]]:
    text = str(raw or "").strip().replace("\\n", "\n").replace("\\t", "\t")
    if not text:
        return None
    s = text.find("{")
    if s < 0:
        return None
    depth = 0
    blob = None
    for i in range(s, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                blob = text[s : i + 1]
                break
    if blob is None:
        return None
    try:
        obj = json.loads(blob)
    except Exception:
        obj = ast.literal_eval(blob)
    return obj if isinstance(obj, dict) else None


def _parse_fault_schedule(raw: str) -> List[Dict[str, Any]]:
    rules: List[Dict[str, Any]] = []
    text = str(raw or "").strip()
    if not text:
        return rules
    for entry in text.split(";"):
        entry = entry.strip()
        if not entry:
            continue
        parts = [p.strip() for p in entry.split(":")]
        if len(parts) == 3 and parts[0].lower().startswith("f"):
            rules.append(
                {
                    "frame": int(parts[0][1:]),
                    "type": parts[1],
                    "kind": parts[2],
                    "fired": False,
                }
            )
    return rules


class NexusControlledVLMResponder:
    def __init__(self) -> None:
        self.source_dir = Path(str(rospy.get_param("~source_dir", ""))).expanduser()
        self.frame_topic = str(rospy.get_param("~frame_topic", "/mot17/frame"))
        self.trigger_topic = str(rospy.get_param("~trigger_topic", "/vlm/trigger"))
        self.decision_topic = str(rospy.get_param("~decision_topic", "/vlm/decision"))
        self.bootstrap_only = bool(rospy.get_param("~bootstrap_only", False))
        self.bad_car_init = bool(rospy.get_param("~bad_car_init", False))
        self.bad_car_init_prior = str(rospy.get_param("~bad_car_init_prior", "0.10,0.90"))
        self.bad_car_init_conf = float(rospy.get_param("~bad_car_init_conf", 0.90))
        self.latency_frames = max(0, int(rospy.get_param("~latency_frames", 60)))
        self.fault_schedule_raw = str(rospy.get_param("~fault_schedule", "")).strip()
        self.collapse_conf = float(rospy.get_param("~collapse_conf", 1.00))
        self.min_subscribers = max(0, int(rospy.get_param("~min_subscribers", 3)))
        self.log_csv_path = os.path.expanduser(
            str(rospy.get_param("~log_csv", "/tmp/nexus_controlled_vlm_responder.csv"))
        )

        self.types = ["person", "biker", "car"]
        self._archived: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {
            t: self._load_archived_csv(t) for t in self.types
        }
        self._fault_rules = _parse_fault_schedule(self.fault_schedule_raw)

        self._lock = threading.Lock()
        self._current_frame = 0
        self._pending: List[Dict[str, Any]] = []
        self._busy: Dict[str, bool] = {t: False for t in self.types}
        self._query_idx = 0

        self._setup_log()
        self.pub_decision = rospy.Publisher(self.decision_topic, String, queue_size=100, latch=True)
        rospy.Subscriber(self.frame_topic, Int32, self._on_frame, queue_size=200)
        rospy.Subscriber(self.trigger_topic, String, self._on_trigger, queue_size=100)
        rospy.Timer(rospy.Duration(1.5), self._bootstrap_once, oneshot=True)

    def _load_archived_csv(self, target_type: str) -> List[Tuple[int, Dict[str, Any]]]:
        candidates = [
            self.source_dir / f"vlm_selector_{target_type}.csv",
            self.source_dir / f"vlm_{target_type}.csv",
        ]
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            raise FileNotFoundError(f"missing archived VLM CSV for {target_type} in {self.source_dir}")
        rows: List[Tuple[int, Dict[str, Any]]] = []
        with path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                desc = _extract_json(row.get("raw_content", ""))
                if not desc:
                    continue
                active = [int(x) for x in desc.get("active_modes", [])]
                excl = [int(x) for x in desc.get("excluded_modes", [])]
                prior = [float(x) for x in desc.get("prior", desc.get("initial_mode_priors", []))]
                if not active or len(active) != len(prior):
                    continue
                frame = int(float(row.get("frame", 1) or 1))
                conf = float(row.get("confidence", desc.get("confidence", 0.85)) or 0.85)
                rows.append(
                    (
                        frame,
                        {
                            "active_modes": active,
                            "excluded_modes": excl,
                            "prior": prior,
                            "confidence": conf,
                            "reason": str(row.get("reason", desc.get("reason", "archived"))).strip(),
                        },
                    )
                )
        if not rows:
            raise RuntimeError(f"no valid descriptor rows in {path}")
        rows.sort(key=lambda x: x[0])
        return rows

    def _archived_descriptor(self, target_type: str, frame: int) -> Dict[str, Any]:
        entries = self._archived[target_type]
        # Nearest archived real VLM decision at or before frame (or first row)
        chosen = entries[0][1]
        for f_num, desc in entries:
            if f_num <= frame:
                chosen = desc
            else:
                break
        return dict(chosen)

    def _setup_log(self) -> None:
        os.makedirs(os.path.dirname(self.log_csv_path), exist_ok=True)
        self._f = open(self.log_csv_path, "w", newline="", encoding="utf-8")
        self._w = csv.writer(self._f)
        self._w.writerow(
            [
                "query_idx",
                "type",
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

    def _make_clean_payload(self, target_type: str, frame: int, signal: str) -> Dict[str, Any]:
        desc = self._archived_descriptor(target_type, frame)
        prior = list(desc["prior"])
        active = list(desc["active_modes"])
        excl = list(desc["excluded_modes"])
        conf = float(desc["confidence"])
        if signal == "bootstrap" and self.bad_car_init and target_type == "car":
            prior = [float(x.strip()) for x in self.bad_car_init_prior.split(",") if x.strip()]
            active = [0, 2]
            excl = []
            conf = self.bad_car_init_conf
        dom_mode = active[max(range(len(prior)), key=lambda i: prior[i])]
        return {
            "frame": int(frame),
            "type": target_type,
            "action": "descriptor_updated",
            "ok": True,
            "message": f"offline_archived:{signal}",
            "trigger_source": signal,
            "response_mode": "mode_descriptor",
            "effective_model_id": dom_mode,
            "model_id": dom_mode,
            "confidence": conf,
            "active_modes": active,
            "excluded_modes": excl,
            "prior": prior,
            "fault_kind": "bad_init" if (signal == "bootstrap" and self.bad_car_init and target_type == "car") else "none",
            "reason": desc.get("reason", "archived"),
        }

    def _make_fault_payload(self, target_type: str, frame: int, fault_kind: str) -> Dict[str, Any]:
        if fault_kind == "malformed_json":
            return {
                "_raw_malformed": "{invalid_json: [0, 2",
                "type": target_type,
                "fault_kind": fault_kind,
                "confidence": 0.0,
                "active_modes": [],
                "excluded_modes": [],
                "prior": [],
                "ok": False,
            }
        if fault_kind == "schema_invalid_mode":
            active, excl, prior, conf = [9, 2], [], [0.90, 0.10], 0.90
        elif fault_kind == "low_conf_inverted":
            if target_type == "car":
                active, excl, prior, conf = [0, 2], [], [0.05, 0.95], 0.15
            elif target_type == "person":
                active, excl, prior, conf = [1, 2], [], [0.05, 0.95], 0.15
            else:
                active, excl, prior, conf = [1, 2], [], [0.95, 0.05], 0.15
        elif fault_kind == "high_conf_collapse_cv":
            if target_type == "car":
                active, excl, prior, conf = [2], [0], [1.0], self.collapse_conf
            else:
                active, excl, prior, conf = [2], [1], [1.0], self.collapse_conf
        elif fault_kind == "high_conf_collapse_static":
            active, excl, prior, conf = [0], [2], [1.0], self.collapse_conf
        elif fault_kind == "high_conf_collapse_grw":
            active, excl, prior, conf = [1], [2], [1.0], self.collapse_conf
        else:
            return self._make_clean_payload(target_type, frame, "forced_clean")

        dom_mode = active[max(range(len(prior)), key=lambda i: prior[i])]
        return {
            "frame": int(frame),
            "type": target_type,
            "action": "descriptor_updated",
            "ok": True,
            "message": f"controlled_fault:{fault_kind}",
            "trigger_source": "scheduled_fault",
            "response_mode": "mode_descriptor",
            "effective_model_id": dom_mode,
            "model_id": dom_mode,
            "confidence": conf,
            "active_modes": active,
            "excluded_modes": excl,
            "prior": prior,
            "fault_kind": fault_kind,
            "reason": f"controlled fault={fault_kind}",
        }

    def _emit_payload(self, payload: Dict[str, Any], target_type: str, trig_f: int, deliv_f: int, signal: str) -> None:
        self._query_idx += 1
        self._w.writerow(
            [
                self._query_idx,
                target_type,
                trig_f,
                deliv_f,
                signal,
                payload.get("fault_kind", "none"),
                f"{float(payload.get('confidence', 0.0)):.3f}",
                json.dumps(payload.get("active_modes", [])),
                json.dumps(payload.get("excluded_modes", [])),
                json.dumps(payload.get("prior", [])),
                "1" if payload.get("ok", False) else "0",
            ]
        )
        self._f.flush()
        if "_raw_malformed" in payload:
            self.pub_decision.publish(String(data=str(payload["_raw_malformed"])))
        else:
            self.pub_decision.publish(String(data=json.dumps(payload, ensure_ascii=False, sort_keys=True)))

    def _bootstrap_once(self, _event: Any) -> None:
        deadline = rospy.Time.now() + rospy.Duration(15.0)
        while (
            not rospy.is_shutdown()
            and self.pub_decision.get_num_connections() < self.min_subscribers
            and rospy.Time.now() < deadline
        ):
            rospy.sleep(0.1)
        with self._lock:
            for t in self.types:
                payload = self._make_clean_payload(t, 1, "bootstrap")
                self._emit_payload(payload, t, 1, 1, "bootstrap")
                rospy.sleep(0.05)

    def _on_trigger(self, msg: String) -> None:
        if self.bootstrap_only:
            return
        try:
            data = json.loads(msg.data)
        except Exception:
            return
        t = str(data.get("type", "")).strip()
        if t not in self.types:
            return
        frame = int(data.get("frame", self._current_frame))
        if frame <= 1:
            return
        signal = str(data.get("signal", "external_trigger")).strip()
        with self._lock:
            if self._busy[t]:
                return
            self._busy[t] = True
            deliver = max(frame, self._current_frame) + self.latency_frames
            self._pending.append(
                {
                    "type": t,
                    "trigger_frame": frame,
                    "deliver_frame": deliver,
                    "signal": signal,
                }
            )

    def _on_frame(self, msg: Int32) -> None:
        frame = int(msg.data)
        due_clean: List[Dict[str, Any]] = []
        due_faults: List[Dict[str, Any]] = []
        with self._lock:
            self._current_frame = frame
            keep: List[Dict[str, Any]] = []
            for item in self._pending:
                if frame >= item["deliver_frame"]:
                    due_clean.append(item)
                else:
                    keep.append(item)
            self._pending = keep
            for rule in self._fault_rules:
                if not rule["fired"] and frame >= rule["frame"]:
                    rule["fired"] = True
                    due_faults.append(rule)

        for item in due_clean:
            t = item["type"]
            payload = self._make_clean_payload(t, item["trigger_frame"], item["signal"])
            with self._lock:
                self._emit_payload(payload, t, item["trigger_frame"], frame, item["signal"])
                self._busy[t] = False

        for rule in due_faults:
            t = str(rule["type"])
            kind = str(rule["kind"])
            payload = self._make_fault_payload(t, frame, kind)
            with self._lock:
                self._emit_payload(payload, t, frame, frame, "scheduled_fault")

    def shutdown(self) -> None:
        try:
            self._f.close()
        except Exception:
            pass


def main() -> None:
    rospy.init_node("nexus_controlled_vlm_responder", anonymous=False)
    node = NexusControlledVLMResponder()
    rospy.on_shutdown(node.shutdown)
    rospy.spin()


if __name__ == "__main__":
    main()
