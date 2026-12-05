#!/usr/bin/env python3
import csv
import json
import math
import os
import time
from typing import Any, Dict, Optional, Set

import rospy
from geometry_msgs.msg import PoseStamped
from phd_msgs.msg import RangeBearing, RangeBearingArray, Target, TargetArray
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Int32, String


def load_seqinfo(seq_path):
    info_path = os.path.join(seq_path, "seqinfo.ini")
    info = {}
    with open(info_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("["):
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                info[k.strip()] = v.strip()
    return info


def load_gt(seq_path, frame_start, frame_end):
    gt_path = os.path.join(seq_path, "gt", "gt.txt")
    data = {}
    with open(gt_path, "r") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 6:
                continue
            frame = int(row[0])
            if frame < frame_start or frame > frame_end:
                continue
            # row: frame, id, bb_left, bb_top, bb_width, bb_height, conf, class, ...
            bb_left = float(row[2])
            bb_top = float(row[3])
            bb_w = float(row[4])
            bb_h = float(row[5])
            conf = float(row[6]) if len(row) > 6 else 1.0
            if conf <= 0.0:
                continue
            cls = int(float(row[7])) if len(row) > 7 else 1
            data.setdefault(frame, []).append((bb_left, bb_top, bb_w, bb_h, cls))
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


class MOT17PublisherMulticlass:
    def __init__(self):
        self.seq_path = rospy.get_param("~seq_path")
        self.frame_start = int(rospy.get_param("~frame_start", 1))
        self.frame_end = int(rospy.get_param("~frame_end", -1))
        self.map_width = float(rospy.get_param("~map_width", 40.0))
        self.map_height = float(rospy.get_param("~map_height", 30.0))
        self.map_frame = rospy.get_param("~map_frame", "map")
        self.rate_hz = float(rospy.get_param("~rate", 30.0))
        self.loop = rospy.get_param("~loop", False)
        self.wait_for_subscribers = bool(rospy.get_param("~wait_for_subscribers", True))
        self.wait_timeout_sec = float(rospy.get_param("~wait_timeout_sec", 10.0))
        self.post_run_sleep_sec = float(rospy.get_param("~post_run_sleep_sec", 2.0))

        self.publish_image = bool(rospy.get_param("~publish_image", False))
        self.publish_measurements = bool(rospy.get_param("~publish_measurements", True))
        self.image_dir = str(rospy.get_param("~image_dir", "img1"))
        self.image_topic = str(rospy.get_param("~image_topic", "/mot17/image/compressed"))

        self.default_type = str(rospy.get_param("~default_type", "person"))
        raw_map = rospy.get_param("~class_id_to_type", {"1": self.default_type})
        self.class_id_to_type = normalize_class_id_to_type(raw_map)
        if not self.class_id_to_type:
            self.class_id_to_type = {1: self.default_type}
        self.allowed_types = set(parse_required_types(rospy.get_param("~allowed_types", "")))
        self.publish_empty_target_frame_marker = bool(
            rospy.get_param("~publish_empty_target_frame_marker", False)
        )

        # Optional gate: pause publishing at a given frame until VLM decision is applied.
        self.wait_for_vlm_decision = bool(rospy.get_param("~wait_for_vlm_decision", False))
        self.vlm_decision_topic = str(rospy.get_param("~vlm_decision_topic", "/vlm/decision"))
        self.vlm_gate_topic = str(
            rospy.get_param("~vlm_gate_topic", self.vlm_decision_topic)
        )
        self.vlm_wait_for_frame = int(rospy.get_param("~vlm_wait_for_frame", self.frame_start))
        self.vlm_wait_timeout_sec = float(rospy.get_param("~vlm_wait_timeout_sec", 30.0))
        self.vlm_required_types = parse_required_types(rospy.get_param("~vlm_required_types", ""))
        self._vlm_gate_done = False
        self._vlm_gate_messages: Dict[int, Dict[str, Dict[str, Any]]] = {}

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

        rospy.loginfo(
            "MOT17PublisherMulticlass using %s frames %d-%d (loop=%s)",
            self.seq_path,
            self.frame_start,
            self.frame_end,
            self.loop,
        )
        rospy.loginfo(
            "Image size (%.1f x %.1f) -> map (%.1f x %.1f) scale (%.2f, %.2f)",
            self.img_w,
            self.img_h,
            self.map_width,
            self.map_height,
            self.scale_x,
            self.scale_y,
        )
        rospy.loginfo("Class map (MOT class id -> type): %s", self.class_id_to_type)
        if self.allowed_types:
            rospy.loginfo("Allowed types filter: %s", sorted(self.allowed_types))
        rospy.loginfo("publish_measurements=%s", self.publish_measurements)
        if self.wait_for_vlm_decision:
            if self.vlm_required_types:
                rospy.loginfo(
                    "VLM gate mode: waiting for frame=%d messages from %s for all required types=%s",
                    self.vlm_wait_for_frame,
                    self.vlm_gate_topic,
                    self.vlm_required_types,
                )
            else:
                rospy.loginfo(
                    "VLM gate mode: waiting for frame=%d first valid message on %s (any type)",
                    self.vlm_wait_for_frame,
                    self.vlm_gate_topic,
                )

        self.pub_measurements = rospy.Publisher("/measurements", RangeBearingArray, queue_size=50)
        self.pub_targets = rospy.Publisher("/target_array", TargetArray, queue_size=50)
        self.pub_frame = rospy.Publisher("/mot17/frame", Int32, queue_size=1)
        self.pub_image = None
        if self.publish_image:
            self.pub_image = rospy.Publisher(self.image_topic, CompressedImage, queue_size=1)
        if self.wait_for_vlm_decision:
            rospy.Subscriber(
                self.vlm_gate_topic, String, self._on_vlm_gate_message, queue_size=50
            )
        self.gt = load_gt(self.seq_path, self.frame_start, self.frame_end)

    def _on_vlm_gate_message(self, msg):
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

    def _wait_for_subscribers(self):
        if not self.wait_for_subscribers:
            return
        t0 = time.time()
        logged = False
        while not rospy.is_shutdown():
            meas_conn = self.pub_measurements.get_num_connections()
            tar_conn = self.pub_targets.get_num_connections()
            measurements_ready = (not self.publish_measurements) or (meas_conn > 0)
            if measurements_ready and tar_conn > 0:
                rospy.loginfo("Subscribers ready: /measurements=%d, /target_array=%d", meas_conn, tar_conn)
                return
            if not logged:
                rospy.loginfo(
                    "Waiting for subscribers (timeout=%.1fs): /measurements, /target_array",
                    self.wait_timeout_sec,
                )
                logged = True
            if self.wait_timeout_sec >= 0 and (time.time() - t0) > self.wait_timeout_sec:
                rospy.logwarn(
                    "Timeout waiting for subscribers; continuing anyway (connections: /measurements=%d, /target_array=%d)",
                    meas_conn,
                    tar_conn,
                )
                return
            rospy.sleep(0.05)

    def run(self):
        self._wait_for_subscribers()
        period_sec = (1.0 / self.rate_hz) if self.rate_hz > 0.0 else 0.0
        iteration = 0
        while not rospy.is_shutdown():
            iteration += 1
            rospy.loginfo("Starting iteration %d", iteration)
            next_pub_wall = None

            for frame in range(self.frame_start, self.frame_end + 1):
                if rospy.is_shutdown():
                    break
                if period_sec > 0.0 and next_pub_wall is not None:
                    now_wall = time.time()
                    sleep_sec = next_pub_wall - now_wall
                    if sleep_sec > 0.0:
                        rospy.sleep(sleep_sec)
                    else:
                        next_pub_wall = now_wall

                msg = RangeBearingArray()
                targets_msg = TargetArray()
                msg.pose = PoseStamped()
                msg.pose.header.seq = frame
                msg.pose.header.frame_id = self.map_frame
                msg.pose.pose.orientation.w = 1.0
                msg.child_frame_id = "mot17_sensor"
                self.pub_frame.publish(Int32(data=frame))

                if self.pub_image is not None:
                    img_path = os.path.join(self.seq_path, self.image_dir, f"{frame:06d}.jpg")
                    try:
                        with open(img_path, "rb") as f:
                            data = f.read()
                        img_msg = CompressedImage()
                        img_msg.header.stamp = rospy.Time.now()
                        img_msg.header.seq = frame
                        img_msg.header.frame_id = "mot17_camera"
                        img_msg.format = "jpeg"
                        img_msg.data = data
                        self.pub_image.publish(img_msg)
                    except FileNotFoundError:
                        rospy.logwarn_throttle(5.0, "MOT17 image not found: %s", img_path)
                    except Exception as e:
                        rospy.logwarn_throttle(5.0, "Failed to publish MOT17 image %s: %s", img_path, e)

                if self.wait_for_vlm_decision and not self._vlm_gate_done and frame == self.vlm_wait_for_frame:
                    deadline = time.time() + max(0.0, self.vlm_wait_timeout_sec)
                    got = False
                    required_set = set(self.vlm_required_types)
                    got_types: Set[str] = set()
                    logged_types: Set[str] = set()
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
                                    "VLM gate received frame=%d message on %s type=%s stage=%s action=%s effective_model_id=%s (%d/%d)",
                                    frame,
                                    self.vlm_gate_topic,
                                    decision_type,
                                    str(payload.get("stage", "decision")),
                                    str(payload.get("action", "")),
                                    str(payload.get("effective_model_id", None)),
                                    len(got_types),
                                    len(required_set),
                                )
                            if got_types == required_set:
                                got = True
                                break
                        else:
                            payload = None
                            for candidate in frame_payloads.values():
                                if self._is_valid_vlm_gate_payload(candidate):
                                    payload = candidate
                                    break
                            if payload is None:
                                rospy.sleep(0.05)
                                continue
                            rospy.loginfo(
                                "VLM gate satisfied at frame=%d via %s: type=%s stage=%s action=%s ok=%s effective_model_id=%s",
                                frame,
                                self.vlm_gate_topic,
                                str(payload.get("type", "")).strip(),
                                str(payload.get("stage", "decision")),
                                str(payload.get("action", "")),
                                bool(payload.get("ok", False)),
                                str(payload.get("effective_model_id", None)),
                            )
                            got = True
                            break
                        rospy.sleep(0.05)
                    if not got:
                        if required_set:
                            missing = sorted(list(required_set - got_types))
                            rospy.logwarn(
                                "VLM gate timeout at frame=%d after %.1fs waiting on %s; got=%s missing=%s; continuing",
                                frame,
                                self.vlm_wait_timeout_sec,
                                self.vlm_gate_topic,
                                sorted(list(got_types)),
                                missing,
                            )
                        else:
                            rospy.logwarn(
                                "VLM gate timeout at frame=%d after %.1fs waiting on %s; continuing",
                                frame,
                                self.vlm_wait_timeout_sec,
                                self.vlm_gate_topic,
                            )
                    self._vlm_gate_done = True

                stamp = rospy.Time.now()
                msg.pose.header.stamp = stamp

                detections = self.gt.get(frame, [])
                for (bb_left, bb_top, bb_w, bb_h, cls) in detections:
                    cx_pix = bb_left + 0.5 * bb_w
                    cy_pix = bb_top + 0.5 * bb_h
                    x = cx_pix / self.scale_x - 0.5 * self.map_width
                    y = cy_pix / self.scale_y - 0.5 * self.map_height
                    r = math.hypot(x, y)
                    bearing = math.atan2(y, x)
                    det_type = self.class_id_to_type.get(int(cls), self.default_type)
                    if self.allowed_types and det_type not in self.allowed_types:
                        continue

                    z = RangeBearing()
                    z.header.stamp = stamp
                    z.header.seq = frame
                    z.header.frame_id = self.map_frame
                    z.min_range = 0.0
                    z.max_range = 60.0
                    z.min_bearing = -math.pi
                    z.max_bearing = math.pi
                    z.bearing = bearing
                    z.range = r
                    z.confidence = 1.0
                    z.type = det_type
                    msg.array.append(z)

                    t = Target()
                    t.header.stamp = stamp
                    t.header.seq = frame
                    t.header.frame_id = self.map_frame
                    t.child_frame_id = "mot17_sensor"
                    t.pose.position.x = x
                    t.pose.position.y = y
                    t.pose.position.z = 0.0
                    t.pose.orientation.w = 1.0
                    t.type = det_type
                    targets_msg.array.append(t)

                if self.publish_empty_target_frame_marker and not targets_msg.array:
                    # Carry frame alignment through `/target_array` even on empty GT frames.
                    # The marker is placed well outside the map so OSPA filtering ignores it.
                    marker = Target()
                    marker.header.stamp = stamp
                    marker.header.seq = frame
                    marker.header.frame_id = self.map_frame
                    marker.child_frame_id = "mot17_sensor"
                    marker.pose.position.x = -1.5 * self.map_width
                    marker.pose.position.y = -1.5 * self.map_height
                    marker.pose.position.z = 0.0
                    marker.pose.orientation.w = 1.0
                    marker.type = self.default_type
                    targets_msg.array.append(marker)

                if self.publish_measurements:
                    self.pub_measurements.publish(msg)
                self.pub_targets.publish(targets_msg)
                if period_sec > 0.0:
                    if next_pub_wall is None:
                        next_pub_wall = time.time() + period_sec
                    else:
                        next_pub_wall += period_sec

            if not self.loop:
                rospy.loginfo("Finished publishing all frames (loop=False)")
                if self.post_run_sleep_sec > 0.0:
                    rospy.loginfo("post_run_sleep_sec=%.2f: waiting before exit", self.post_run_sleep_sec)
                    rospy.sleep(self.post_run_sleep_sec)
                break
            else:
                rospy.loginfo("Completed iteration %d, restarting...", iteration)


if __name__ == "__main__":
    rospy.init_node("mot17_publisher_multiclass")
    node = MOT17PublisherMulticlass()
    node.run()
