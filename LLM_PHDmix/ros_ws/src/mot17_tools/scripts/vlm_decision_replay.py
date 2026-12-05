#!/usr/bin/env python3
import ast
import csv
import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import rospy
from std_msgs.msg import Int32, String


def _extract_first_json_object(raw: str) -> Optional[str]:
    text = str(raw).strip()
    if not text:
        return None
    if text.startswith("{") and text.endswith("}"):
        return text
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    for idx in range(start, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return float(default)


def _to_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return int(default)


def _parse_str_list(raw: Any, default: List[str]) -> List[str]:
    if isinstance(raw, list):
        items = raw
    else:
        items = str(raw).split(",")
    out = [str(item).strip() for item in items if str(item).strip()]
    return out if out else list(default)


class VLMDecisionReplay:
    def __init__(self) -> None:
        self.decision_topic = str(rospy.get_param("~decision_topic", "/vlm/decision"))
        self.frame_topic = str(rospy.get_param("~frame_topic", "/mot17/frame"))
        self.source_dir = Path(str(rospy.get_param("~source_dir", ""))).expanduser()
        self.csv_prefix = str(rospy.get_param("~csv_prefix", "")).strip()
        self.replay_mode = str(rospy.get_param("~replay_mode", "init_only")).strip().lower()
        if self.replay_mode not in {"init_only", "bootstrap_first", "scheduled"}:
            raise ValueError(
                f"unsupported replay_mode={self.replay_mode!r}; "
                "expected 'init_only', 'bootstrap_first', or 'scheduled'"
            )
        self.initial_delay_sec = float(rospy.get_param("~initial_delay_sec", 1.5))
        self.repeat_count = max(1, int(rospy.get_param("~repeat_count", 1)))
        self.repeat_interval_sec = max(
            0.0, float(rospy.get_param("~repeat_interval_sec", 0.6))
        )
        self.keep_alive_sec = max(0.0, float(rospy.get_param("~keep_alive_sec", 3.0)))
        self.min_subscribers = max(0, int(rospy.get_param("~min_subscribers", 4)))
        self.subscriber_wait_timeout_sec = max(
            0.0, float(rospy.get_param("~subscriber_wait_timeout_sec", 10.0))
        )
        self.default_frame = int(rospy.get_param("~frame", 1))
        self.remap_bootstrap_frame = bool(rospy.get_param("~remap_bootstrap_frame", True))
        self.use_applied_frame = bool(rospy.get_param("~use_applied_frame", True))
        self.target_types = _parse_str_list(
            rospy.get_param("~target_types", "person,biker,car"),
            ["person", "biker", "car"],
        )

        self._lock = threading.Lock()
        self._startup_done = False
        self.pub = rospy.Publisher(self.decision_topic, String, queue_size=50)
        self._payloads: List[Dict[str, Any]] = []
        self._scheduled_events: List[Dict[str, Any]] = []
        self._next_sched_idx = 0
        self._load_all_payloads()

        if self.replay_mode == "scheduled":
            rospy.Subscriber(self.frame_topic, Int32, self._on_frame, queue_size=200)
        rospy.Timer(rospy.Duration(self.initial_delay_sec), self._publish_all, oneshot=True)

    def _csv_path_for_type(self, target_type: str) -> Path:
        explicit = str(rospy.get_param(f"~{target_type}_csv", "")).strip()
        if explicit:
            return Path(explicit).expanduser()
        if not str(self.source_dir):
            raise RuntimeError(f"missing source_dir or ~{target_type}_csv")
        if self.csv_prefix:
            return self.source_dir / f"{self.csv_prefix}{target_type}.csv"
        for candidate_name in (f"vlm_{target_type}.csv", f"vlm_selector_{target_type}.csv"):
            candidate = self.source_dir / candidate_name
            if candidate.exists():
                return candidate
        return self.source_dir / f"vlm_{target_type}.csv"

    def _row_to_payload(
        self,
        row: Dict[str, Any],
        target_type: str,
        path: Path,
        trigger_source: str,
        force_frame: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        raw_content = str(row.get("raw_content", "")).strip()
        raw_content = raw_content.replace("\\n", "\n").replace("\\t", "\t")
        json_blob = _extract_first_json_object(raw_content)
        if json_blob is None:
            return None
        try:
            descriptor = json.loads(json_blob)
        except json.JSONDecodeError:
            descriptor = ast.literal_eval(json_blob)
        if not isinstance(descriptor, dict):
            return None

        active_modes = descriptor.get("active_modes", descriptor.get("modes", []))
        if not isinstance(active_modes, list) or not active_modes:
            return None
        active_modes = [int(v) for v in active_modes]

        excluded_modes_raw = descriptor.get("excluded_modes", [])
        excluded_modes = (
            [int(v) for v in excluded_modes_raw]
            if isinstance(excluded_modes_raw, list)
            else []
        )

        prior = descriptor.get("prior", descriptor.get("initial_mode_priors", []))
        if not isinstance(prior, list) or len(prior) != len(active_modes):
            return None
        prior = [float(v) for v in prior]

        dominant_idx = max(range(len(prior)), key=lambda idx: prior[idx])
        effective_model_id = int(active_modes[dominant_idx])

        confidence = _to_float(row.get("confidence", descriptor.get("confidence", 0.0)))
        used_model = str(row.get("used_model", "")).strip() or "replayed"
        reason = str(row.get("reason", descriptor.get("reason", "replayed"))).strip()
        frame = (
            int(force_frame)
            if force_frame is not None
            else _to_int(row.get("frame", self.default_frame), self.default_frame)
        )

        return {
            "frame": frame,
            "type": target_type,
            "action": "descriptor_updated",
            "ok": True,
            "message": "replayed_descriptor",
            "trigger_source": trigger_source,
            "response_mode": "mode_descriptor",
            "current_model_id": None,
            "effective_model_id": effective_model_id,
            "confidence": confidence,
            "reason": reason,
            "used_model": used_model,
            "model_id": effective_model_id,
            "active_modes": active_modes,
            "excluded_modes": excluded_modes,
            "prior": prior,
            "descriptor_payload": descriptor,
        }

    def _load_valid_rows(self, target_type: str) -> List[Dict[str, Any]]:
        path = self._csv_path_for_type(target_type)
        if not path.exists():
            raise FileNotFoundError(f"missing replay csv for {target_type}: {path}")
        with path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise RuntimeError(f"empty replay csv for {target_type}: {path}")

        valid_payloads: List[Dict[str, Any]] = []
        for row in rows:
            if str(row.get("ok", "")).strip() not in {"1", "true", "True"}:
                continue
            payload = self._row_to_payload(
                row,
                target_type,
                path,
                trigger_source="replay_scheduled"
                if self.replay_mode == "scheduled"
                else "replay_init",
            )
            if payload is not None:
                valid_payloads.append(payload)

        if not valid_payloads:
            # Fallback to last row with valid JSON for strict legacy parity.
            fallback = self._row_to_payload(
                rows[-1], target_type, path, trigger_source="replay_init"
            )
            if fallback is None:
                raise RuntimeError(f"no JSON descriptor found in {path}")
            valid_payloads.append(fallback)
        return valid_payloads

    def _load_applied_frame_map(self, target_type: str) -> Dict[int, int]:
        """Map trigger frame -> exact online applied_frame from source_dir ospa.txt + vlm_mode_<type>.csv."""
        if not self.use_applied_frame or not str(self.source_dir):
            return {}
        ospa_path = self.source_dir / "ospa.txt"
        mode_csv = self.source_dir / f"vlm_mode_{target_type}.csv"
        if not ospa_path.is_file() or not mode_csv.is_file():
            return {}
        ospa_times: List[Any] = []
        for raw in ospa_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) >= 2:
                ospa_times.append((float(parts[0]), int(parts[1])))
        if not ospa_times:
            return {}
        last_frame = ospa_times[-1][1]
        mapping: Dict[int, int] = {}
        with mode_csv.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if str(row.get("ok", "")).strip() not in {"1", "true", "True"}:
                    continue
                trig_f = _to_int(row.get("frame", -1), -1)
                t_app = _to_float(row.get("time_sec", -1.0), -1.0)
                if trig_f < 0 or t_app < 0.0:
                    continue
                app_f = last_frame + 1
                for ot, fr in ospa_times:
                    if ot >= t_app:
                        app_f = fr
                        break
                mapping[trig_f] = app_f
        return mapping

    def _load_all_payloads(self) -> None:
        self._payloads = []
        self._scheduled_events = []
        for target_type in self.target_types:
            valid = self._load_valid_rows(target_type)
            if self.replay_mode == "init_only":
                chosen = dict(valid[-1])
                chosen["trigger_source"] = "replay_init"
                self._payloads.append(chosen)
            elif self.replay_mode == "bootstrap_first":
                chosen = dict(valid[0])
                chosen["trigger_source"] = "replay_bootstrap"
                if self.remap_bootstrap_frame:
                    chosen["frame"] = self.default_frame
                self._payloads.append(chosen)
            else:
                first = dict(valid[0])
                first["trigger_source"] = "replay_init"
                if self.remap_bootstrap_frame:
                    first["frame"] = self.default_frame
                self._payloads.append(first)
                app_map = self._load_applied_frame_map(target_type)
                for later in valid[1:]:
                    trig_f = int(later["frame"])
                    if trig_f > self.default_frame:
                        if trig_f in app_map:
                            app_f = int(app_map[trig_f])
                            later["applied_frame"] = app_f
                            later["publish_frame"] = max(self.default_frame, app_f - 1)
                        else:
                            later["applied_frame"] = trig_f + 1
                            later["publish_frame"] = trig_f
                        self._scheduled_events.append(later)

            rospy.loginfo(
                "vlm_decision_replay loaded %s (%s, %d valid rows) from %s",
                target_type,
                self.replay_mode,
                len(valid),
                self._csv_path_for_type(target_type),
            )
        self._scheduled_events.sort(
            key=lambda item: (int(item.get("publish_frame", item["frame"])), str(item["type"]))
        )
        if self.replay_mode == "scheduled":
            rospy.loginfo(
                "vlm_decision_replay scheduled %d post-bootstrap events (trig->pub/app) %s",
                len(self._scheduled_events),
                [
                    (e["frame"], e.get("publish_frame", e["frame"]), e.get("applied_frame", e["frame"] + 1), e["type"])
                    for e in self._scheduled_events
                ],
            )

    def _on_frame(self, msg: Int32) -> None:
        frame = int(msg.data)
        to_publish: List[Dict[str, Any]] = []
        with self._lock:
            if not self._startup_done:
                return
            while self._next_sched_idx < len(self._scheduled_events):
                ev = self._scheduled_events[self._next_sched_idx]
                pub_f = int(ev.get("publish_frame", ev["frame"]))
                if pub_f <= frame:
                    to_publish.append(ev)
                    self._next_sched_idx += 1
                else:
                    break
        for payload in to_publish:
            rospy.loginfo(
                "vlm_decision_replay scheduled publish %s at live_frame=%d (trig_frame=%d, applied_frame=%d)",
                payload["type"],
                frame,
                payload["frame"],
                payload.get("applied_frame", payload["frame"] + 1),
            )
            self.pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))

    def _publish_all(self, _event: rospy.timer.TimerEvent) -> None:
        if not self._payloads:
            rospy.logerr("vlm_decision_replay has no payloads to publish")
            return

        if self.min_subscribers > 0:
            deadline = rospy.Time.now().to_sec() + self.subscriber_wait_timeout_sec
            while not rospy.is_shutdown():
                connections = self.pub.get_num_connections()
                if connections >= self.min_subscribers:
                    rospy.loginfo(
                        "vlm_decision_replay found %d subscribers on %s",
                        connections,
                        self.decision_topic,
                    )
                    break
                if rospy.Time.now().to_sec() >= deadline:
                    rospy.logwarn(
                        "vlm_decision_replay timed out waiting for %d subscribers "
                        "on %s (have %d); publishing anyway",
                        self.min_subscribers,
                        self.decision_topic,
                        connections,
                    )
                    break
                rospy.sleep(0.2)

        for repeat_idx in range(self.repeat_count):
            for payload in self._payloads:
                if rospy.is_shutdown():
                    return
                rospy.loginfo(
                    "vlm_decision_replay publish %s frame=%s mode=%s repeat=%d/%d",
                    payload["type"],
                    payload["frame"],
                    self.replay_mode,
                    repeat_idx + 1,
                    self.repeat_count,
                )
                self.pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))
                rospy.sleep(0.1)
            if repeat_idx + 1 < self.repeat_count:
                rospy.sleep(self.repeat_interval_sec)

        with self._lock:
            self._startup_done = True

        if self.replay_mode == "scheduled":
            rospy.loginfo(
                "vlm_decision_replay startup complete; staying alive for %d scheduled events",
                len(self._scheduled_events),
            )
            return

        if self.keep_alive_sec > 0.0:
            rospy.sleep(self.keep_alive_sec)
        rospy.signal_shutdown("replay_complete")


def main() -> None:
    rospy.init_node("vlm_decision_replay")
    VLMDecisionReplay()
    rospy.spin()


if __name__ == "__main__":
    main()
