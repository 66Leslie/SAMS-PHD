#!/usr/bin/env python3
import csv
import json
import math
import os
import time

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
            # row: frame, id, bb_left, bb_top, bb_width, bb_height, conf, ...
            bb_left = float(row[2])
            bb_top = float(row[3])
            bb_w = float(row[4])
            bb_h = float(row[5])
            conf = float(row[6]) if len(row) > 6 else 1.0
            if conf <= 0.0:
                continue
            data.setdefault(frame, []).append((bb_left, bb_top, bb_w, bb_h))
    return data


class MOT17Publisher:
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
        self.image_dir = str(rospy.get_param("~image_dir", "img1"))
        self.image_topic = str(rospy.get_param("~image_topic", "/mot17/image/compressed"))
        self.sync_image_to_processed_frame = bool(
            rospy.get_param("~sync_image_to_processed_frame", False)
        )
        self.publish_measurements = bool(rospy.get_param("~publish_measurements", True))
        self.wait_for_processed_frame = bool(rospy.get_param("~wait_for_processed_frame", False))
        self.processed_frame_topic = str(
            rospy.get_param("~processed_frame_topic", "/phd_filter/processed_frame")
        )
        self.processed_frame_timeout_sec = float(
            rospy.get_param("~processed_frame_timeout_sec", 2.0)
        )
        self._last_processed_frame = 0

        # Optional gate: pause publishing at a given frame until VLM decision is applied.
        self.wait_for_vlm_decision = bool(rospy.get_param("~wait_for_vlm_decision", False))
        self.vlm_decision_topic = str(rospy.get_param("~vlm_decision_topic", "/vlm/decision"))
        self.vlm_wait_for_frame = int(rospy.get_param("~vlm_wait_for_frame", self.frame_start))
        self.vlm_wait_timeout_sec = float(rospy.get_param("~vlm_wait_timeout_sec", 30.0))
        self._vlm_gate_done = False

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

        rospy.loginfo("MOT17Publisher using %s frames %d-%d (loop=%s)",
                      self.seq_path, self.frame_start, self.frame_end, self.loop)
        rospy.loginfo("Image size (%.1f x %.1f) -> map (%.1f x %.1f) scale (%.2f, %.2f)",
                      self.img_w, self.img_h, self.map_width, self.map_height, self.scale_x, self.scale_y)

        # Larger queues improve offline determinism: consumers (esp. OSPA) may lag behind the publish loop.
        self.pub_measurements = None
        if self.publish_measurements:
            self.pub_measurements = rospy.Publisher("/measurements", RangeBearingArray, queue_size=50)
        self.pub_targets = rospy.Publisher("/target_array", TargetArray, queue_size=50)
        self.pub_frame = rospy.Publisher("/mot17/frame", Int32, queue_size=1)
        self.pub_image = None
        if self.publish_image:
            self.pub_image = rospy.Publisher(self.image_topic, CompressedImage, queue_size=1)
        self.sub_processed_frame = None
        if self.wait_for_processed_frame:
            self.sub_processed_frame = rospy.Subscriber(
                self.processed_frame_topic,
                Int32,
                self._on_processed_frame,
                queue_size=50,
            )
        self.gt = load_gt(self.seq_path, self.frame_start, self.frame_end)

    def _on_processed_frame(self, msg: Int32) -> None:
        self._last_processed_frame = int(msg.data)

    def _wait_for_processed_frame(self, frame: int) -> None:
        if not self.wait_for_processed_frame:
            return
        deadline = time.time() + max(0.0, self.processed_frame_timeout_sec)
        while not rospy.is_shutdown():
            if self._last_processed_frame == frame:
                return
            if time.time() >= deadline:
                rospy.logwarn(
                    "Timed out waiting for processed frame=%d on %s; continuing",
                    frame,
                    self.processed_frame_topic,
                )
                return
            rospy.sleep(0.002)

    def _publish_image(self, frame: int) -> None:
        if self.pub_image is None:
            return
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

    def _wait_for_subscribers(self) -> None:
        if not self.wait_for_subscribers:
            return
        t0 = time.time()
        logged = False
        while not rospy.is_shutdown():
            meas_conn = self.pub_measurements.get_num_connections() if self.pub_measurements is not None else 0
            tar_conn = self.pub_targets.get_num_connections()
            if self.publish_measurements and meas_conn > 0 and tar_conn > 0:
                rospy.loginfo("Subscribers ready: /measurements=%d, /target_array=%d", meas_conn, tar_conn)
                return
            if (not self.publish_measurements) and tar_conn > 0:
                rospy.loginfo("Subscribers ready: /target_array=%d (publish_measurements=false)", tar_conn)
                return
            if not logged:
                if self.publish_measurements:
                    rospy.loginfo(
                        "Waiting for subscribers (timeout=%.1fs): /measurements, /target_array",
                        self.wait_timeout_sec,
                    )
                else:
                    rospy.loginfo(
                        "Waiting for subscribers (timeout=%.1fs): /target_array",
                        self.wait_timeout_sec,
                    )
                logged = True
            if self.wait_timeout_sec >= 0 and (time.time() - t0) > self.wait_timeout_sec:
                if self.publish_measurements:
                    rospy.logwarn(
                        "Timeout waiting for subscribers; continuing anyway (connections: /measurements=%d, /target_array=%d)",
                        meas_conn,
                        tar_conn,
                    )
                else:
                    rospy.logwarn(
                        "Timeout waiting for subscribers; continuing anyway (connections: /target_array=%d)",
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
                # Keep publish pacing deterministic and avoid catch-up bursts after long
                # gate waits (e.g., first-frame VLM inference). Catch-up can shrink the
                # next dt and change filter behavior significantly.
                if period_sec > 0.0 and next_pub_wall is not None:
                    now_wall = time.time()
                    sleep_sec = next_pub_wall - now_wall
                    if sleep_sec > 0.0:
                        rospy.sleep(sleep_sec)
                    else:
                        # Behind schedule: reset phase instead of publishing bursts.
                        next_pub_wall = now_wall

                msg = RangeBearingArray()
                targets_msg = TargetArray()
                msg.pose = PoseStamped()
                # NOTE: For fair offline comparisons, we want measurement timestamps to reflect
                # the actual publish time. When VLM gating is enabled, we may block for seconds
                # at a given frame; stamping *before* that wait makes dt appear huge to the
                # filter and can dramatically change behavior even if the motion model is the same.
                msg.pose.header.seq = frame
                msg.pose.header.frame_id = self.map_frame
                msg.pose.pose.orientation.w = 1.0  # identity
                msg.child_frame_id = "mot17_sensor"
                self.pub_frame.publish(Int32(data=frame))

                image_published_early = False
                if self.pub_image is not None and (
                    not self.sync_image_to_processed_frame
                    or (
                        self.wait_for_vlm_decision
                        and not self._vlm_gate_done
                        and frame == self.vlm_wait_for_frame
                    )
                ):
                    self._publish_image(frame)
                    image_published_early = True

                if (
                    self.wait_for_vlm_decision
                    and not self._vlm_gate_done
                    and frame == self.vlm_wait_for_frame
                ):
                    deadline = time.time() + max(0.0, self.vlm_wait_timeout_sec)
                    got = False
                    while not rospy.is_shutdown() and time.time() < deadline:
                        remaining = max(0.01, min(0.5, deadline - time.time()))
                        try:
                            decision_msg = rospy.wait_for_message(self.vlm_decision_topic, String, timeout=remaining)
                        except rospy.ROSException:
                            continue
                        try:
                            payload = json.loads(decision_msg.data)
                        except Exception:
                            continue
                        if int(payload.get("frame", -1)) != frame:
                            continue
                        action = str(payload.get("action", ""))
                        ok = bool(payload.get("ok", False))
                        effective = payload.get("effective_model_id", None)
                        if not ok:
                            continue
                        if action not in (
                            "switched",
                            "same_as_current_skip",
                            "dry_run_switch",
                            "descriptor_updated",
                        ):
                            continue
                        rospy.loginfo(
                            "VLM gate satisfied at frame=%d: action=%s ok=%s effective_model_id=%s",
                            frame,
                            action,
                            ok,
                            str(effective),
                        )
                        got = True
                        break
                    if not got:
                        rospy.logwarn(
                            "VLM gate timeout at frame=%d after %.1fs waiting on %s; continuing",
                            frame,
                            self.vlm_wait_timeout_sec,
                            self.vlm_decision_topic,
                        )
                    self._vlm_gate_done = True

                stamp = rospy.Time.now()
                msg.pose.header.stamp = stamp

                detections = self.gt.get(frame, [])
                for (bb_left, bb_top, bb_w, bb_h) in detections:
                    cx_pix = bb_left + 0.5 * bb_w
                    cy_pix = bb_top + 0.5 * bb_h
                    # 将图像左上角原点换算为地图中心原点
                    x = cx_pix / self.scale_x - 0.5 * self.map_width
                    y = cy_pix / self.scale_y - 0.5 * self.map_height
                    r = math.hypot(x, y)
                    bearing = math.atan2(y, x)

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
                    z.type = "person"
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
                    t.type = "person"
                    targets_msg.array.append(t)

                if self.pub_measurements is not None:
                    self.pub_measurements.publish(msg)
                self.pub_targets.publish(targets_msg)
                self._wait_for_processed_frame(frame)
                if self.sync_image_to_processed_frame and self.pub_image is not None:
                    if not image_published_early or self.wait_for_processed_frame:
                        self._publish_image(frame)
                if period_sec > 0.0:
                    if next_pub_wall is None:
                        next_pub_wall = time.time() + period_sec
                    else:
                        next_pub_wall += period_sec
            
            # 如果不循环，运行完一次就退出
            if not self.loop:
                rospy.loginfo("Finished publishing all frames (loop=False)")
                if self.post_run_sleep_sec > 0.0:
                    rospy.loginfo("post_run_sleep_sec=%.2f: waiting before exit", self.post_run_sleep_sec)
                    rospy.sleep(self.post_run_sleep_sec)
                break
            else:
                rospy.loginfo("Completed iteration %d, restarting...", iteration)


if __name__ == "__main__":
    rospy.init_node("mot17_publisher")
    node = MOT17Publisher()
    node.run()
