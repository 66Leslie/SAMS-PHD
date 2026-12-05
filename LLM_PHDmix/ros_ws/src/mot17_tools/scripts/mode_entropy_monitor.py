#!/usr/bin/env python3
import csv
import datetime
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional

import rospy
from phd_msgs.msg import ParticleArray
from std_msgs.msg import Int32, String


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


class ModeEntropyMonitor:
    def __init__(self) -> None:
        self.target_type = str(rospy.get_param("~type", "car")).strip()
        self.mode_ids = _parse_int_list(rospy.get_param("~mode_ids", "0,2"))
        self.phd_topic = str(rospy.get_param("~phd_topic", "/phd"))
        self.frame_topic = str(rospy.get_param("~frame_topic", "/mot17/frame"))
        self.decision_topic = str(rospy.get_param("~decision_topic", "/vlm/decision"))
        self.trigger_topic = str(rospy.get_param("~trigger_topic", "/vlm/trigger"))

        self.min_particles = int(rospy.get_param("~min_particles", 10))
        self.min_total_weight = float(rospy.get_param("~min_total_weight", 0.1))
        self.bootstrap_frame = int(rospy.get_param("~bootstrap_frame", 1))
        self.cooldown_frames = int(rospy.get_param("~cooldown_frames", 120))
        self.max_silence_frames = int(rospy.get_param("~max_silence_frames", 450))
        self.pending_decision_max_frames = int(
            rospy.get_param("~pending_decision_max_frames", 180)
        )
        self.entropy_rise_threshold = float(
            rospy.get_param("~entropy_rise_threshold", 0.15)
        )
        self.entropy_fall_threshold = float(
            rospy.get_param("~entropy_fall_threshold", 0.25)
        )
        self.enable_fall_trigger = bool(
            rospy.get_param("~enable_fall_trigger", False)
        )
        self.min_trigger_entropy = float(
            rospy.get_param("~min_trigger_entropy", 0.0)
        )
        self.log_csv_path = os.path.expanduser(
            rospy.get_param("~log_csv", "~/.ros/mode_entropy_monitor.csv")
        )

        self._last_frame: Optional[int] = None
        self._last_entropy: Optional[float] = None
        self._last_particle_count = 0
        self._last_total_weight = 0.0
        self._last_signal_frame: Optional[int] = None
        self._last_vlm_frame: Optional[int] = None
        self._last_vlm_entropy: Optional[float] = None
        self._awaiting_decision = False

        self._setup_log()

        self._trigger_pub = rospy.Publisher(
            self.trigger_topic, String, queue_size=10, latch=False
        )
        rospy.Subscriber(self.frame_topic, Int32, self._on_frame, queue_size=100)
        rospy.Subscriber(self.phd_topic, ParticleArray, self._on_phd, queue_size=10)
        rospy.Subscriber(
            self.decision_topic, String, self._on_decision, queue_size=50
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
                "particle_count",
                "total_weight",
                "entropy",
                "entropy_delta_from_last_vlm",
                "signal",
                "triggered",
                "reason",
            ]
        )
        self._log_f.flush()

    def _log(
        self,
        frame: int,
        entropy: Optional[float],
        signal: str,
        triggered: bool,
        reason: str,
    ) -> None:
        delta = ""
        if entropy is not None and self._last_vlm_entropy is not None:
            delta = f"{entropy - self._last_vlm_entropy:.6f}"
        self._log_w.writerow(
            [
                f"{rospy.Time.now().to_sec():.9f}",
                frame,
                self.target_type,
                self._last_particle_count,
                f"{self._last_total_weight:.6f}",
                "" if entropy is None else f"{entropy:.6f}",
                delta,
                signal,
                "1" if triggered else "0",
                reason,
            ]
        )
        self._log_f.flush()

    def _on_frame(self, msg: Int32) -> None:
        self._last_frame = int(msg.data)

    def _decision_is_effective(self, payload: Dict[str, Any]) -> bool:
        if str(payload.get("type", "")).strip() != self.target_type:
            return False
        if not bool(payload.get("ok", False)):
            return False
        action = str(payload.get("action", "")).strip()
        return action in (
            "descriptor_updated",
            "updated",
            "dry_run_switch",
            "switched",
            "same_as_current_skip",
        )

    def _on_decision(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
        except Exception:
            return
        if str(payload.get("type", "")).strip() != self.target_type:
            return
        action = str(payload.get("action", "")).strip()
        if action in (
            "cooldown_skip",
            "busy_skip",
            "single_shot_done_skip",
            "no_image",
            "infer_error",
            "below_confidence_threshold",
        ):
            self._awaiting_decision = False
            return
        if not self._decision_is_effective(payload):
            return
        self._last_vlm_frame = int(payload.get("frame", -1))
        self._last_vlm_entropy = self._last_entropy
        self._awaiting_decision = False

    def _compute_entropy(self, msg: ParticleArray) -> Optional[float]:
        weights_by_mode = {mode_id: 0.0 for mode_id in self.mode_ids}
        particle_count = 0
        total_weight = 0.0

        for particle in msg.particles:
            if particle.type != self.target_type:
                continue
            if particle.motion_model_id not in weights_by_mode:
                continue
            w = max(0.0, float(particle.w))
            weights_by_mode[particle.motion_model_id] += w
            total_weight += w
            particle_count += 1

        self._last_particle_count = particle_count
        self._last_total_weight = total_weight

        if particle_count < self.min_particles:
            return None
        if total_weight < self.min_total_weight:
            return None

        probs = []
        for mode_id in self.mode_ids:
            probs.append(weights_by_mode[mode_id] / total_weight)

        if len(probs) <= 1:
            return 0.0

        entropy = 0.0
        for p in probs:
            if p <= 0.0:
                continue
            entropy -= p * math.log(p)
        return entropy / math.log(float(len(probs)))

    def _cooldown_ok(self, frame: int) -> bool:
        if self._last_signal_frame is None:
            return True
        return (frame - self._last_signal_frame) >= self.cooldown_frames

    def _publish_trigger(
        self,
        frame: int,
        entropy: float,
        signal: str,
        reason: str,
    ) -> None:
        payload = {
            "type": self.target_type,
            "frame": frame,
            "source": "mode_entropy_monitor",
            "signal": signal,
            "reason": reason,
            "entropy": entropy,
            "particle_count": self._last_particle_count,
            "total_weight": self._last_total_weight,
        }
        if self._last_vlm_entropy is not None:
            payload["delta_from_last_vlm"] = entropy - self._last_vlm_entropy
        self._trigger_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))
        self._last_signal_frame = frame
        self._awaiting_decision = True
        self._log(frame, entropy, signal, True, reason)

    def _on_phd(self, msg: ParticleArray) -> None:
        frame = self._last_frame
        if frame is None and msg.header.seq != 0:
            frame = int(msg.header.seq)
        if frame is None:
            return

        entropy = self._compute_entropy(msg)
        self._last_entropy = entropy
        if entropy is None:
            self._log(frame, None, "insufficient_mass", False, "skip")
            return

        if (
            self._awaiting_decision
            and self._last_signal_frame is not None
            and (frame - self._last_signal_frame) < self.pending_decision_max_frames
        ):
            self._log(frame, entropy, "awaiting_decision", False, "awaiting_decision")
            return

        if not self._cooldown_ok(frame):
            self._log(frame, entropy, "cooldown", False, "cooldown")
            return

        if self._last_vlm_frame is None:
            if frame >= self.bootstrap_frame:
                self._publish_trigger(frame, entropy, "bootstrap", "bootstrap")
            else:
                self._log(frame, entropy, "bootstrap_wait", False, "waiting")
            return

        delta = entropy - (self._last_vlm_entropy or 0.0)
        if (
            delta >= self.entropy_rise_threshold
            and entropy >= self.min_trigger_entropy
        ):
            self._publish_trigger(frame, entropy, "entropy_rise", "entropy_rise")
            return

        if (
            frame - self._last_vlm_frame >= self.max_silence_frames
            and entropy >= self.min_trigger_entropy
        ):
            self._publish_trigger(frame, entropy, "timeout", "max_silence")
            return

        if self.enable_fall_trigger and delta <= -self.entropy_fall_threshold:
            self._publish_trigger(frame, entropy, "entropy_fall", "entropy_fall")
            return

        self._log(frame, entropy, "stable", False, "stable")


def main() -> None:
    rospy.init_node("mode_entropy_monitor")
    ModeEntropyMonitor()
    rospy.spin()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
