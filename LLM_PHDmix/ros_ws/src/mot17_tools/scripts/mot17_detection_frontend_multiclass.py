#!/usr/bin/env python3
import csv
import json
import math
import os
import random
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import rospy
from geometry_msgs.msg import PoseStamped
from phd_msgs.msg import RangeBearing, RangeBearingArray
from std_msgs.msg import Int32, String


def load_seqinfo(seq_path: str) -> Dict[str, str]:
    info_path = os.path.join(seq_path, "seqinfo.ini")
    info: Dict[str, str] = {}
    with open(info_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("["):
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                info[k.strip()] = v.strip()
    return info


def load_detections(
    det_path: str, frame_start: int, frame_end: int
) -> Dict[int, List[Tuple[float, float, float, float, float, int]]]:
    data: Dict[int, List[Tuple[float, float, float, float, float, int]]] = {}
    with open(det_path, "r") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 6:
                continue
            try:
                frame = int(float(row[0]))
                bb_left = float(row[2])
                bb_top = float(row[3])
                bb_w = float(row[4])
                bb_h = float(row[5])
                conf = float(row[6]) if len(row) > 6 else 1.0
                cls = int(float(row[7])) if len(row) > 7 else 1
            except ValueError:
                continue
            if frame < frame_start or frame > frame_end:
                continue
            if conf <= 0.0:
                continue
            data.setdefault(frame, []).append((bb_left, bb_top, bb_w, bb_h, conf, cls))
    return data


def normalize_class_id_to_type(raw):
    out = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            try:
                out[int(k)] = str(v)
            except Exception:
                continue
    return out


def parse_required_types(raw):
    values = []
    seen = set()
    if raw is None:
        return values
    if isinstance(raw, list):
        items = raw
    else:
        items = str(raw).split(",")
    for item in items:
        t = str(item).strip()
        if not t or t in seen:
            continue
        seen.add(t)
        values.append(t)
    return values


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _as_float(v, default: float) -> float:
    if isinstance(v, (float, int)):
        return float(v)
    if isinstance(v, str):
        s = v.strip()
        if s.startswith("deg(") and s.endswith(")"):
            inner = float(s[4:-1])
            return inner * math.pi / 180.0
        if s.startswith("rad(") and s.endswith(")"):
            inner = float(s[4:-1])
            return inner
        return float(s)
    return default


class MOT17DetectionFrontendMulticlass:
    def __init__(self):
        self.seq_path = str(rospy.get_param("~seq_path"))
        self.frame_start = int(rospy.get_param("~frame_start", 1))
        self.frame_end = int(rospy.get_param("~frame_end", -1))
        self.map_width = float(rospy.get_param("~map_width", 40.0))
        self.map_height = float(rospy.get_param("~map_height", 30.0))
        self.map_frame = str(rospy.get_param("~map_frame", "map"))
        self.frame_topic = str(rospy.get_param("~frame_topic", "/mot17/frame"))
        self.child_frame_id = str(rospy.get_param("~child_frame_id", "mot17_sensor"))

        raw_map = rospy.get_param("~class_id_to_type", {"1": "person"})
        self.class_id_to_type = normalize_class_id_to_type(raw_map)
        if not self.class_id_to_type:
            self.class_id_to_type = {1: "person"}
        self.default_type = str(rospy.get_param("~default_type", "person"))

        self.det_file = str(rospy.get_param("~det_file", os.path.join(self.seq_path, "det", "det.txt")))
        self.det_conf_min = float(rospy.get_param("~det_conf_min", 0.5))
        self.use_detection_confidence = bool(rospy.get_param("~use_detection_confidence", True))
        self.bbox_jitter_px = float(rospy.get_param("~bbox_jitter_px", 1.5))
        self.miss_rate_scale = float(rospy.get_param("~miss_rate_scale", 1.0))
        self.use_sensor_params = bool(rospy.get_param("~use_sensor_params", True))
        self.sensor_param_ns = str(rospy.get_param("~sensor_param_ns", "/phd_filter/sensor")).rstrip("/")

        self.wait_for_subscribers = bool(rospy.get_param("~wait_for_subscribers", True))
        self.wait_timeout_sec = float(rospy.get_param("~wait_timeout_sec", 30.0))
        self.wait_for_vlm_decision = bool(rospy.get_param("~wait_for_vlm_decision", False))
        self.vlm_decision_topic = str(rospy.get_param("~vlm_decision_topic", "/vlm/decision"))
        self.vlm_wait_for_frame = int(rospy.get_param("~vlm_wait_for_frame", self.frame_start))
        self.vlm_wait_timeout_sec = float(rospy.get_param("~vlm_wait_timeout_sec", 30.0))
        self.vlm_required_types = parse_required_types(rospy.get_param("~vlm_required_types", ""))
        self._vlm_gate_done = False
        self._vlm_gate_messages: Dict[int, Dict[str, Dict[str, Any]]] = {}

        seed = int(rospy.get_param("~seed", 0))
        self.rand = random.Random(seed)

        seqinfo = load_seqinfo(self.seq_path)
        self.img_w = float(seqinfo.get("imWidth", 1920))
        self.img_h = float(seqinfo.get("imHeight", 1080))
        if self.frame_end < 0:
            self.frame_end = int(seqinfo.get("seqLength", 200))

        self.scale_x = self.img_w / self.map_width
        self.scale_y = self.img_h / self.map_height
        img_aspect = self.img_w / self.img_h if self.img_h > 0.0 else 0.0
        map_aspect = self.map_width / self.map_height if self.map_height > 0.0 else 0.0
        aspect_rel_err = abs(img_aspect - map_aspect) / max(1e-9, img_aspect) if img_aspect > 0.0 else 0.0
        if aspect_rel_err > 0.05:
            rospy.logwarn(
                "Map/image aspect mismatch for %s: image=(%.1f x %.1f, aspect=%.4f) map=(%.3f x %.3f, aspect=%.4f). "
                "This causes anisotropic x/y scaling (scale_x=%.3f, scale_y=%.3f). "
                "Generate per-sequence map args with prepare_seq_map.py.",
                self.seq_path,
                self.img_w,
                self.img_h,
                img_aspect,
                self.map_width,
                self.map_height,
                map_aspect,
                self.scale_x,
                self.scale_y,
            )

        self.range_min = 0.0
        self.range_max = 60.0
        self.bearing_min = -math.pi
        self.bearing_max = math.pi
        self.std_dev_rr = 0.0
        self.std_dev_bb = 0.0
        self.det_prob: List[Tuple[float, float]] = [(0.0, 1.0), (60.0, 1.0)]
        self._load_sensor_params()

        self.det = load_detections(self.det_file, self.frame_start, self.frame_end)

        self.pub_measurements = rospy.Publisher("/measurements", RangeBearingArray, queue_size=50)
        self.sub_frame = rospy.Subscriber(self.frame_topic, Int32, self.cb_frame, queue_size=200)
        if self.wait_for_vlm_decision:
            rospy.Subscriber(
                self.vlm_decision_topic, String, self._on_vlm_gate_message, queue_size=50
            )

        rospy.loginfo(
            "MOT17DetectionFrontendMulticlass seq=%s det=%s frames=%d-%d conf_min=%.3f jitter=%.3f miss_scale=%.3f classes=%s",
            self.seq_path,
            self.det_file,
            self.frame_start,
            self.frame_end,
            self.det_conf_min,
            self.bbox_jitter_px,
            self.miss_rate_scale,
            self.class_id_to_type,
        )
        if self.wait_for_vlm_decision:
            rospy.loginfo(
                "Detection frontend VLM gate: waiting for frame=%d decisions from types=%s",
                self.vlm_wait_for_frame,
                self.vlm_required_types,
            )

    def _get_sensor_param(self, key: str, default):
        return rospy.get_param(f"{self.sensor_param_ns}/{key}", default)

    def _load_sensor_params(self) -> None:
        if not self.use_sensor_params:
            return

        self.range_min = _as_float(self._get_sensor_param("range_min", self.range_min), self.range_min)
        self.range_max = _as_float(self._get_sensor_param("range_max", self.range_max), self.range_max)
        self.bearing_min = _as_float(self._get_sensor_param("bearing_min", self.bearing_min), self.bearing_min)
        self.bearing_max = _as_float(self._get_sensor_param("bearing_max", self.bearing_max), self.bearing_max)
        self.std_dev_rr = _as_float(self._get_sensor_param("std_dev_rr", 0.0), 0.0)
        self.std_dev_bb = _as_float(self._get_sensor_param("std_dev_bb", 0.0), 0.0)

        raw = self._get_sensor_param("det_prob", [])
        parsed: List[Tuple[float, float]] = []
        if isinstance(raw, list):
            for item in raw:
                if not isinstance(item, dict):
                    continue
                if "range" not in item or "prob" not in item:
                    continue
                r = _as_float(item["range"], 0.0)
                p = _as_float(item["prob"], 1.0)
                parsed.append((r, _clamp(p, 0.0, 1.0)))
        parsed.sort(key=lambda x: x[0])
        if len(parsed) >= 2:
            self.det_prob = parsed

    def _interp_det_prob(self, r: float) -> float:
        if not self.det_prob:
            return 1.0
        if r <= self.det_prob[0][0]:
            return self.det_prob[0][1]
        if r >= self.det_prob[-1][0]:
            return self.det_prob[-1][1]
        for i in range(len(self.det_prob) - 1):
            r0, p0 = self.det_prob[i]
            r1, p1 = self.det_prob[i + 1]
            if r0 <= r <= r1:
                frac = 0.0 if abs(r1 - r0) < 1e-12 else (r - r0) / (r1 - r0)
                return p0 + frac * (p1 - p0)
        return self.det_prob[-1][1]

    def _wait_for_subscribers(self) -> None:
        if not self.wait_for_subscribers:
            return
        t0 = time.time()
        logged = False
        while not rospy.is_shutdown():
            conn = self.pub_measurements.get_num_connections()
            if conn > 0:
                rospy.loginfo("Detection frontend subscriber ready: /measurements=%d", conn)
                return
            if not logged:
                rospy.loginfo("Waiting for /measurements subscribers (timeout=%.1fs)", self.wait_timeout_sec)
                logged = True
            if self.wait_timeout_sec >= 0 and (time.time() - t0) > self.wait_timeout_sec:
                rospy.logwarn("Timeout waiting for /measurements subscribers; continuing anyway")
                return
            rospy.sleep(0.05)

    def _on_vlm_gate_message(self, msg: String) -> None:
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
        gate_type = str(payload.get("type", "")).strip() or "__any__"
        self._vlm_gate_messages.setdefault(frame, {})[gate_type] = payload

    def _is_valid_vlm_gate_payload(self, payload: Optional[Dict[str, Any]]) -> bool:
        if not payload:
            return False
        if not bool(payload.get("ok", False)):
            return False
        stage = str(payload.get("stage", "")).strip().lower()
        if stage == "applied":
            return True
        action = str(payload.get("action", "")).strip()
        return action in (
            "switched",
            "same_as_current_skip",
            "dry_run_switch",
            "descriptor_updated",
            "updated",
        )

    def _wait_for_vlm_gate(self, frame: int) -> None:
        if (
            not self.wait_for_vlm_decision
            or self._vlm_gate_done
            or frame != self.vlm_wait_for_frame
        ):
            return

        deadline = time.time() + max(0.0, self.vlm_wait_timeout_sec)
        required_set = set(self.vlm_required_types)
        got_types: Set[str] = set()
        logged_types: Set[str] = set()
        got = False

        while not rospy.is_shutdown() and time.time() < deadline:
            frame_payloads = self._vlm_gate_messages.get(frame, {})
            if required_set:
                for decision_type in sorted(required_set):
                    payload = frame_payloads.get(decision_type)
                    if not self._is_valid_vlm_gate_payload(payload):
                        continue
                    got_types.add(decision_type)
                    if decision_type in logged_types:
                        continue
                    logged_types.add(decision_type)
                    rospy.loginfo(
                        "Detection frontend VLM gate received frame=%d type=%s (%d/%d)",
                        frame,
                        decision_type,
                        len(got_types),
                        len(required_set),
                    )
                if got_types == required_set:
                    got = True
                    break
            else:
                for payload in frame_payloads.values():
                    if self._is_valid_vlm_gate_payload(payload):
                        got = True
                        break
                if got:
                    break
            rospy.sleep(0.05)

        if not got:
            rospy.logwarn(
                "Detection frontend VLM gate timeout at frame=%d after %.1fs; got=%s missing=%s; continuing",
                frame,
                self.vlm_wait_timeout_sec,
                sorted(list(got_types)),
                sorted(list(required_set - got_types)),
            )
        self._vlm_gate_done = True

    def cb_frame(self, msg_frame: Int32) -> None:
        frame = int(msg_frame.data)
        if frame < self.frame_start or frame > self.frame_end:
            return
        self._wait_for_vlm_gate(frame)

        msg = RangeBearingArray()
        msg.pose = PoseStamped()
        msg.pose.header.stamp = rospy.Time.now()
        msg.pose.header.seq = frame
        msg.pose.header.frame_id = self.map_frame
        msg.pose.pose.orientation.w = 1.0
        msg.child_frame_id = self.child_frame_id

        dets = self.det.get(frame, [])
        for (bb_left, bb_top, bb_w, bb_h, conf, cls) in dets:
            if conf < self.det_conf_min:
                continue

            cx_pix = bb_left + 0.5 * bb_w
            cy_pix = bb_top + 0.5 * bb_h
            if self.bbox_jitter_px > 0.0:
                cx_pix += self.rand.gauss(0.0, self.bbox_jitter_px)
                cy_pix += self.rand.gauss(0.0, self.bbox_jitter_px)

            x = cx_pix / self.scale_x - 0.5 * self.map_width
            y = cy_pix / self.scale_y - 0.5 * self.map_height
            r = math.hypot(x, y)
            bearing = math.atan2(y, x)

            if self.use_sensor_params:
                p_det = _clamp(self._interp_det_prob(r), 0.0, 1.0)
                p_miss = _clamp((1.0 - p_det) * self.miss_rate_scale, 0.0, 1.0)
                if self.rand.random() < p_miss:
                    continue
                if self.std_dev_rr > 0.0:
                    r += self.rand.gauss(0.0, self.std_dev_rr)
                if self.std_dev_bb > 0.0:
                    bearing += self.rand.gauss(0.0, self.std_dev_bb)
                if r < self.range_min or r > self.range_max:
                    continue
                if bearing < self.bearing_min or bearing > self.bearing_max:
                    continue

            z = RangeBearing()
            z.header.stamp = msg.pose.header.stamp
            z.header.seq = frame
            z.header.frame_id = self.map_frame
            z.min_range = self.range_min
            z.max_range = self.range_max
            z.min_bearing = self.bearing_min
            z.max_bearing = self.bearing_max
            z.bearing = bearing
            z.range = r
            # Older generated RangeBearing Python classes may not expose the
            # optional confidence field even when newer .msg sources define it.
            if hasattr(z, "confidence"):
                z.confidence = _clamp(conf, 0.0, 1.0) if self.use_detection_confidence else 1.0
            z.type = self.class_id_to_type.get(int(cls), self.default_type)
            msg.array.append(z)

        self.pub_measurements.publish(msg)

    def run(self) -> None:
        self._wait_for_subscribers()
        rospy.spin()


if __name__ == "__main__":
    rospy.init_node("mot17_detection_frontend_multiclass")
    node = MOT17DetectionFrontendMulticlass()
    node.run()
