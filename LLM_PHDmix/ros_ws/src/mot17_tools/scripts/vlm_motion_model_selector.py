#!/usr/bin/env python3
import ast
import base64
import csv
import datetime
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import rospy
from phd_msgs.srv import SetMotionModel
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Int32, String


def _strip_code_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\n", "", s)
        s = re.sub(r"\n```$", "", s)
    return s.strip()


def _extract_first_json_object(s: str) -> Optional[str]:
    s = s.strip()
    if not s:
        return None
    if s.startswith("{") and s.endswith("}"):
        return s
    start = s.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(s)):
        c = s[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return s[start : i + 1]
    return None


def _load_response_object(raw: str) -> Dict[str, Any]:
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        try:
            obj = ast.literal_eval(raw)
        except Exception as exc:
            raise RuntimeError(f"response parse error: {exc}") from exc
    if not isinstance(obj, dict):
        raise RuntimeError("response object must be a mapping")
    return obj


def _http_post_json(
    url: str,
    headers: Dict[str, str],
    payload: Dict[str, Any],
    timeout_sec: float,
) -> Dict[str, Any]:
    try:
        import requests  # type: ignore
    except Exception:
        requests = None

    body = json.dumps(payload).encode("utf-8")
    if requests is not None:
        r = requests.post(url, headers=headers, data=body, timeout=timeout_sec)
        if r.status_code < 200 or r.status_code >= 300:
            raise RuntimeError(f"http {r.status_code}: {r.text[:600]}")
        return r.json()

    import urllib.request

    req = urllib.request.Request(url=url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        return json.loads(resp.read().decode("utf-8"))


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


def _normalize_probs(probs: List[float]) -> List[float]:
    if not probs:
        return []
    clipped = [max(0.0, float(x)) for x in probs]
    total = sum(clipped)
    if total <= 0.0:
        return [1.0 / float(len(clipped)) for _ in clipped]
    return [x / total for x in clipped]


def _is_retryable_vlm_error(msg: str) -> bool:
    text = msg.lower()
    retry_tokens = (
        "timeout",
        "timed out",
        "connecttimeout",
        "readtimeout",
        "connection reset",
        "connection aborted",
        "connection broken",
        "remote disconnected",
        "remote end closed connection",
        "temporary failure",
        "temporarily unavailable",
        "service unavailable",
        "max retries exceeded",
        "http 429",
        "http 500",
        "http 502",
        "http 503",
        "http 504",
    )
    return any(token in text for token in retry_tokens)


@dataclass
class Decision:
    confidence: float
    reason: str
    raw_content: str
    used_model: str
    model_id: Optional[int]
    response_mode: str
    active_modes: Optional[List[int]] = None
    excluded_modes: Optional[List[int]] = None
    prior: Optional[List[float]] = None
    descriptor_payload: Optional[Dict[str, Any]] = None


class VLMMotionModelSelector:
    def __init__(self) -> None:
        self.target_type = str(rospy.get_param("~type", "person")).strip()
        self.start_frame = int(rospy.get_param("~start_frame", 1))
        self.frame_stride = int(rospy.get_param("~frame_stride", 10))
        self.min_hold_frames = int(
            rospy.get_param("~min_hold_frames", self.frame_stride)
        )
        self.confidence_threshold = float(
            rospy.get_param("~confidence_threshold", 0.0)
        )
        self.dry_run = bool(rospy.get_param("~dry_run", False))
        self.single_shot = bool(rospy.get_param("~single_shot", False))
        self.reapply_when_same = bool(
            rospy.get_param("~reapply_when_same", False)
        )
        self.freeze_after_first_cycle = bool(
            rospy.get_param("~freeze_after_first_cycle", False)
        )
        self.image_wait_sec = float(rospy.get_param("~image_wait_sec", 0.5))
        self.image_wait_poll_sec = float(
            rospy.get_param("~image_wait_poll_sec", 0.01)
        )
        self.response_mode = str(
            rospy.get_param("~response_mode", "single_model")
        ).strip().lower()
        if self.response_mode not in ("single_model", "mode_descriptor"):
            raise ValueError(
                "response_mode must be 'single_model' or 'mode_descriptor'"
            )
        self.allowed_model_ids = _parse_int_list(
            rospy.get_param("~allowed_model_ids", "0,1,2")
        )
        if not self.allowed_model_ids:
            self.allowed_model_ids = [0, 1, 2]
        self.allowed_model_ids = sorted(set(self.allowed_model_ids))

        self.instruction_file = str(
            rospy.get_param("~instruction_file", "")
        ).strip()
        self.instruction, self.instruction_source = self._resolve_instruction()
        self.instruction_sha256 = hashlib.sha256(
            self.instruction.encode("utf-8")
        ).hexdigest()

        self.frame_topic = str(rospy.get_param("~frame_topic", "/mot17/frame"))
        self.image_topic = str(
            rospy.get_param("~image_topic", "/mot17/image/compressed")
        )
        self.service_name = str(
            rospy.get_param("~service", "/phd_filter/set_motion_model")
        )

        default_base = os.environ.get(
            "VLM_API_BASE",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
        self.api_base = str(
            rospy.get_param("~api_base", default_base)
        ).rstrip("/")
        self.model = str(
            rospy.get_param("~model", os.environ.get("VLM_MODEL", "qwen3.8-flash"))
        )
        fallback_raw = rospy.get_param(
            "~fallback_models",
            [],
        )
        if isinstance(fallback_raw, str):
            fallback = [x.strip() for x in fallback_raw.split(",") if x.strip()]
        elif isinstance(fallback_raw, list):
            fallback = [str(x).strip() for x in fallback_raw if str(x).strip()]
        else:
            fallback = []
        self.fallback_models = [m for m in fallback if m and m != self.model]
        self.api_key_env = str(rospy.get_param("~api_key_env", "DASHSCOPE_API_KEY"))
        self.enable_thinking = bool(rospy.get_param("~enable_thinking", False))
        self.timeout_sec = float(rospy.get_param("~timeout_sec", 25.0))
        self.request_max_attempts = max(
            1, int(rospy.get_param("~request_max_attempts", 3))
        )
        self.request_retry_backoff_sec = max(
            0.0, float(rospy.get_param("~request_retry_backoff_sec", 2.0))
        )

        self.external_trigger_enabled = bool(
            rospy.get_param("~external_trigger_enabled", False)
        )
        self.trigger_topic = str(rospy.get_param("~trigger_topic", "/vlm/trigger"))
        self.trigger_type_strict = bool(
            rospy.get_param("~trigger_type_strict", True)
        )

        self.log_csv_path = os.path.expanduser(
            rospy.get_param("~log_csv", "~/.ros/vlm_switch_log.csv")
        )
        self.overwrite_log = bool(rospy.get_param("~overwrite_log", False))

        self.decision_topic = str(rospy.get_param("~decision_topic", "/vlm/decision"))
        self.pub_decision = rospy.Publisher(
            self.decision_topic, String, queue_size=10, latch=True
        )

        self._last_images: Dict[int, CompressedImage] = {}
        self._last_frame: Optional[int] = None
        initial_model_id = int(rospy.get_param("~initial_model_id", 1))
        self._current_model_id: Optional[int] = initial_model_id
        self._last_switch_frame: Optional[int] = None
        self._done_once = False
        self._busy = False
        self._switch_srv = None
        self._loop_freeze_active = False
        self._cached_reuse_decision: Optional[Decision] = None
        self._cached_reuse_effective_model_id: Optional[int] = initial_model_id

        self._setup_log()

        rospy.loginfo(
            "VLM prompt provenance: source=%s sha256=%s",
            self.instruction_source,
            self.instruction_sha256,
        )

        rospy.loginfo(
            "vlm_motion_model_selector configured: response_mode=%s "
            "start_frame=%d frame_stride=%d min_hold_frames=%d "
            "model=%s api_base=%s timeout_sec=%.1f request_max_attempts=%d "
            "request_retry_backoff_sec=%.1f dry_run=%s single_shot=%s "
            "freeze_after_first_cycle=%s "
            "external_trigger_enabled=%s trigger_topic=%s allowed_model_ids=%s",
            self.response_mode,
            self.start_frame,
            self.frame_stride,
            self.min_hold_frames,
            self.model,
            self.api_base,
            self.timeout_sec,
            self.request_max_attempts,
            self.request_retry_backoff_sec,
            self.dry_run,
            self.single_shot,
            self.freeze_after_first_cycle,
            self.external_trigger_enabled,
            self.trigger_topic,
            self.allowed_model_ids,
        )

        rospy.Subscriber(
            self.image_topic, CompressedImage, self._on_image, queue_size=5
        )
        rospy.Subscriber(self.frame_topic, Int32, self._on_frame, queue_size=50)
        if self.external_trigger_enabled:
            rospy.Subscriber(
                self.trigger_topic, String, self._on_external_trigger, queue_size=50
            )

        if self.response_mode == "single_model" and not self.dry_run:
            rospy.loginfo("waiting for %s", self.service_name)
            rospy.wait_for_service(self.service_name)
            self._switch_srv = rospy.ServiceProxy(self.service_name, SetMotionModel)

    def _setup_log(self) -> None:
        path = self.log_csv_path
        if os.path.exists(path) and not self.overwrite_log:
            base, ext = os.path.splitext(path)
            if not ext:
                ext = ".csv"
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            path = f"{base}_{ts}{ext}"
            self.log_csv_path = path

        os.makedirs(os.path.dirname(self.log_csv_path), exist_ok=True)
        self._log_f = open(self.log_csv_path, "w", newline="", encoding="utf-8")
        self._log_w = csv.writer(self._log_f)
        self._log_w.writerow(
            [
                "time_sec",
                "frame",
                "triggered",
                "used_model",
                "chosen_model_id",
                "confidence",
                "infer_ms",
                "ok",
                "message",
                "reason",
                "raw_content",
                "instruction_source",
                "instruction_sha256",
            ]
        )
        self._log_f.flush()

    def _log(
        self,
        frame: int,
        triggered: bool,
        decision: Optional[Decision],
        ok: bool,
        msg: str,
        infer_ms: Optional[float] = None,
    ) -> None:
        chosen_model_id = ""
        if decision is not None and decision.model_id is not None:
            chosen_model_id = str(decision.model_id)
        self._log_w.writerow(
            [
                f"{rospy.Time.now().to_sec():.9f}",
                str(frame),
                "1" if triggered else "0",
                "" if decision is None else decision.used_model,
                chosen_model_id,
                "" if decision is None else f"{decision.confidence:.4f}",
                "" if infer_ms is None else f"{infer_ms:.2f}",
                "1" if ok else "0",
                msg,
                "" if decision is None else decision.reason,
                ""
                if decision is None
                else decision.raw_content.replace("\n", "\\n"),
                self.instruction_source,
                self.instruction_sha256,
            ]
        )
        self._log_f.flush()

    def _publish_decision(
        self,
        frame: int,
        decision: Optional[Decision],
        infer_ms: Optional[float],
        action: str,
        ok: bool,
        message: str,
        current_before: Optional[int],
        effective_model_id: Optional[int],
        trigger_source: str,
        trigger_payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        payload: Dict[str, Any] = {
            "frame": frame,
            "type": self.target_type,
            "action": action,
            "ok": ok,
            "message": message,
            "trigger_source": trigger_source,
            "response_mode": self.response_mode,
            "current_model_id": current_before,
            "effective_model_id": effective_model_id,
            "instruction_source": self.instruction_source,
            "instruction_sha256": self.instruction_sha256,
        }
        if infer_ms is not None:
            payload["infer_ms"] = infer_ms
        if trigger_payload:
            payload["trigger_payload"] = trigger_payload
        if decision is not None:
            payload["confidence"] = decision.confidence
            payload["reason"] = decision.reason
            payload["used_model"] = decision.used_model
            if decision.model_id is not None:
                payload["model_id"] = decision.model_id
            if decision.active_modes is not None:
                payload["active_modes"] = decision.active_modes
            if decision.excluded_modes is not None:
                payload["excluded_modes"] = decision.excluded_modes
            if decision.prior is not None:
                payload["prior"] = decision.prior
            if decision.descriptor_payload is not None:
                payload["descriptor_payload"] = decision.descriptor_payload
        self.pub_decision.publish(
            String(data=json.dumps(payload, ensure_ascii=False))
        )

    def _on_image(self, msg: CompressedImage) -> None:
        self._last_images[int(msg.header.seq)] = msg
        if len(self._last_images) > 200:
            for k in sorted(self._last_images.keys())[:50]:
                self._last_images.pop(k, None)

    def _should_trigger(self, frame: int) -> bool:
        if frame < self.start_frame:
            return False
        if self.frame_stride <= 0:
            return False
        return ((frame - self.start_frame) % self.frame_stride) == 0

    def _cooldown_ok(self, frame: int) -> bool:
        if self._last_switch_frame is None:
            return True
        return (frame - self._last_switch_frame) >= self.min_hold_frames

    def _wait_for_image(self, frame: int) -> Optional[CompressedImage]:
        img = self._last_images.get(frame)
        if img is not None:
            return img
        if self.image_wait_sec <= 0.0:
            return None
        deadline = time.time() + self.image_wait_sec
        poll = max(0.001, self.image_wait_poll_sec)
        while img is None and not rospy.is_shutdown() and time.time() < deadline:
            rospy.sleep(poll)
            img = self._last_images.get(frame)
        return img

    def _on_frame(self, msg: Int32) -> None:
        frame = int(msg.data)
        if self._last_frame is not None and frame < self._last_frame:
            self._handle_frame_wrap(frame)
        self._last_frame = frame
        if self._loop_freeze_active:
            return
        if not self._should_trigger(frame):
            return
        self._process_trigger(frame, "schedule", None)

    def _remember_reuse_state(
        self,
        decision: Optional[Decision],
        effective_model_id: Optional[int],
    ) -> None:
        self._cached_reuse_decision = decision
        self._cached_reuse_effective_model_id = effective_model_id

    def _handle_frame_wrap(self, frame: int) -> None:
        if not self.freeze_after_first_cycle:
            return
        if self._loop_freeze_active:
            return
        if self._cached_reuse_decision is None:
            rospy.logwarn(
                "frame wrap detected at frame=%d but no cached VLM decision is available; continuing normal inference",
                frame,
            )
            return

        self._loop_freeze_active = True
        effective_model_id = self._cached_reuse_effective_model_id
        current_before = self._current_model_id

        if (
            self.response_mode == "single_model"
            and not self.dry_run
            and effective_model_id is not None
            and self._switch_srv is not None
            and self._current_model_id != effective_model_id
        ):
            try:
                res = self._switch_srv(self.target_type, int(effective_model_id))
                if bool(res.success):
                    self._current_model_id = effective_model_id
            except Exception as exc:
                rospy.logwarn(
                    "failed to reapply cached VLM decision after loop wrap for type=%s: %s",
                    self.target_type,
                    exc,
                )

        self._publish_decision(
            frame,
            self._cached_reuse_decision,
            None,
            "loop_reuse_cached",
            True,
            "loop wrap: reuse cached first-cycle result",
            current_before,
            self._cached_reuse_effective_model_id,
            "loop_wrap",
            {"wrapped_from_frame": self._last_frame},
        )
        rospy.loginfo(
            "frame wrap detected at frame=%d; reusing cached first-cycle VLM result for type=%s",
            frame,
            self.target_type,
        )

    def _on_external_trigger(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
        except Exception as exc:
            rospy.logwarn_throttle(
                5.0, "invalid external VLM trigger payload: %s", exc
            )
            return

        trigger_type = str(payload.get("type", "")).strip()
        if self.trigger_type_strict and trigger_type and trigger_type != self.target_type:
            return

        frame = payload.get("frame", None)
        if frame is None:
            frame = self._last_frame
        if frame is None:
            rospy.logwarn_throttle(
                5.0,
                "external VLM trigger ignored because no frame is available yet",
            )
            return

        self._process_trigger(int(frame), "external", payload)

    def _process_trigger(
        self,
        frame: int,
        trigger_source: str,
        trigger_payload: Optional[Dict[str, Any]],
    ) -> None:
        if frame < self.start_frame:
            return
        if self.single_shot and self._done_once:
            self._log(frame, True, None, True, "single_shot: skip")
            self._publish_decision(
                frame,
                None,
                None,
                "single_shot_done_skip",
                True,
                "single_shot: skip",
                self._current_model_id,
                self._current_model_id,
                trigger_source,
                trigger_payload,
            )
            return
        if self._busy:
            self._log(frame, True, None, True, "busy: skip")
            self._publish_decision(
                frame,
                None,
                None,
                "busy_skip",
                True,
                "busy: skip",
                self._current_model_id,
                self._current_model_id,
                trigger_source,
                trigger_payload,
            )
            return
        if not self._cooldown_ok(frame):
            self._log(frame, True, None, True, "cooldown: skip")
            self._publish_decision(
                frame,
                None,
                None,
                "cooldown_skip",
                True,
                "cooldown: skip",
                self._current_model_id,
                self._current_model_id,
                trigger_source,
                trigger_payload,
            )
            return

        img = self._wait_for_image(frame)
        if img is None:
            err_msg = f"no image for frame {frame} on {self.image_topic}"
            self._log(frame, True, None, False, err_msg)
            self._publish_decision(
                frame,
                None,
                None,
                "no_image",
                False,
                err_msg,
                self._current_model_id,
                self._current_model_id,
                trigger_source,
                trigger_payload,
            )
            if self.single_shot:
                self._done_once = True
            return

        self._busy = True
        t0 = time.perf_counter()
        try:
            decision = self._infer(frame, img)
        except Exception as exc:
            infer_ms = (time.perf_counter() - t0) * 1000.0
            err_msg = f"infer_error: {exc}"
            rospy.logwarn("vlm inference failed at frame=%d: %s", frame, exc)
            self._log(frame, True, None, False, err_msg, infer_ms=infer_ms)
            self._publish_decision(
                frame,
                None,
                infer_ms,
                "infer_error",
                False,
                err_msg,
                self._current_model_id,
                self._current_model_id,
                trigger_source,
                trigger_payload,
            )
            self._busy = False
            if self.single_shot:
                self._done_once = True
            return
        infer_ms = (time.perf_counter() - t0) * 1000.0

        current_before = self._current_model_id
        effective_model_id = current_before

        if decision.confidence < self.confidence_threshold:
            msg_out = f"below confidence_threshold={self.confidence_threshold}"
            self._log(frame, True, decision, True, msg_out, infer_ms=infer_ms)
            self._publish_decision(
                frame,
                decision,
                infer_ms,
                "below_confidence_threshold",
                True,
                msg_out,
                current_before,
                effective_model_id,
                trigger_source,
                trigger_payload,
            )
            self._busy = False
            if self.single_shot:
                self._done_once = True
            return

        if self.response_mode == "mode_descriptor":
            effective_model_id = decision.model_id
            self._last_switch_frame = frame
            self._remember_reuse_state(decision, effective_model_id)
            self._log(
                frame,
                True,
                decision,
                True,
                "mode descriptor published",
                infer_ms=infer_ms,
            )
            self._publish_decision(
                frame,
                decision,
                infer_ms,
                "descriptor_updated",
                True,
                "mode descriptor published",
                current_before,
                effective_model_id,
                trigger_source,
                trigger_payload,
            )
            self._busy = False
            if self.single_shot:
                self._done_once = True
            return

        if (
            decision.model_id == self._current_model_id
            and not self.reapply_when_same
        ):
            msg_out = "same as current: skip"
            self._remember_reuse_state(decision, effective_model_id)
            self._log(frame, True, decision, True, msg_out, infer_ms=infer_ms)
            self._publish_decision(
                frame,
                decision,
                infer_ms,
                "same_as_current_skip",
                True,
                msg_out,
                current_before,
                effective_model_id,
                trigger_source,
                trigger_payload,
            )
            self._busy = False
            if self.single_shot:
                self._done_once = True
            return

        if self.dry_run:
            rospy.loginfo(
                "dry_run: would switch type=%s to model_id=%d at frame=%d",
                self.target_type,
                decision.model_id,
                frame,
            )
            self._current_model_id = decision.model_id
            self._last_switch_frame = frame
            effective_model_id = decision.model_id
            self._remember_reuse_state(decision, effective_model_id)
            self._log(frame, True, decision, True, "dry_run", infer_ms=infer_ms)
            self._publish_decision(
                frame,
                decision,
                infer_ms,
                "dry_run_switch",
                True,
                "dry_run",
                current_before,
                effective_model_id,
                trigger_source,
                trigger_payload,
            )
            self._busy = False
            if self.single_shot:
                self._done_once = True
            return

        try:
            res = self._switch_srv(self.target_type, int(decision.model_id))
            ok = bool(res.success)
            msg_out = str(res.message)
        except Exception as exc:
            ok = False
            msg_out = f"service_error: {exc}"

        if ok:
            self._current_model_id = decision.model_id
            self._last_switch_frame = frame
            effective_model_id = decision.model_id
            self._remember_reuse_state(decision, effective_model_id)
            action = "switched"
            rospy.loginfo(
                "switched type=%s to model_id=%d at frame=%d (conf=%.2f)",
                self.target_type,
                decision.model_id,
                frame,
                decision.confidence,
            )
        else:
            action = "switch_failed"
            rospy.logwarn(
                "failed switch type=%s to model_id=%d at frame=%d: %s",
                self.target_type,
                decision.model_id,
                frame,
                msg_out,
            )

        self._log(frame, True, decision, ok, msg_out, infer_ms=infer_ms)
        self._publish_decision(
            frame,
            decision,
            infer_ms,
            action,
            ok,
            msg_out,
            current_before,
            effective_model_id,
            trigger_source,
            trigger_payload,
        )
        self._busy = False
        if self.single_shot:
            self._done_once = True

    def _default_instruction(self) -> str:
        allowed = ",".join(str(x) for x in self.allowed_model_ids)
        if self.response_mode == "mode_descriptor":
            return (
                "You are selecting a scene-level motion prior for an adaptive "
                "multi-target tracker.\n"
                "Interpret `target_type` literally and reason only about that "
                "class.\n"
                "Return ONLY JSON with this schema:\n"
                "{"
                "\"active_modes\": [int,...], "
                "\"excluded_modes\": [int,...], "
                "\"prior\": [float,...], "
                "\"confidence\": 0.0-1.0, "
                "\"reason\": \"...\""
                "}\n"
                f"Allowed motion model ids: [{allowed}].\n"
                "Requirements:\n"
                "- `active_modes` and `prior` must have the same length.\n"
                "- `prior` must sum approximately to 1 across active modes.\n"
                "- `excluded_modes` should list implausible modes, but only when "
                "you have visible evidence.\n"
                "- Keep the reason short and concrete.\n"
                "Use only visible scene evidence. Do not rely on dataset priors."
            )
        return (
            "You are selecting the motion model for an adaptive multi-target "
            "tracker.\n"
            "Interpret `target_type` literally and reason only about that class.\n"
            "Base the decision on short-horizon motion expected from visible "
            "scene affordance, local geometry, and interaction constraints.\n"
            "Return ONLY JSON: "
            "{\"model_id\": 0|1|2, \"confidence\": 0.0-1.0, \"reason\": \"...\"}\n"
            "Model definitions:\n"
            "0 = Static: near-zero motion; suitable for waiting, standing, "
            "parked, or queued targets.\n"
            "1 = GRW (Gaussian Random Walk): random-walk-like maneuvering "
            "motion; heading and speed may vary locally due to avoidance, "
            "turning, stop-go behavior, or many admissible directions.\n"
            "2 = CV (Constant Velocity): approximately stable heading and speed "
            "over a short horizon; suitable when motion is strongly guided by "
            "a clear path, lane, corridor, or dominant travel direction.\n"
            "Keep the reason short and concrete."
        )

    def _resolve_instruction(self) -> Tuple[str, str]:
        """Resolve the prompt once so every decision in a run has one provenance."""
        if self.instruction_file:
            path = os.path.expandvars(os.path.expanduser(self.instruction_file))
            if not os.path.isabs(path):
                repo_root = os.environ.get("SPHD_ROOT", "").strip()
                if repo_root:
                    path = os.path.join(repo_root, path)
            path = os.path.abspath(path)
            if not os.path.isfile(path):
                raise ValueError("instruction_file does not exist: %s" % path)
            with open(path, "r", encoding="utf-8") as handle:
                value = handle.read().strip()
            if not value:
                raise ValueError("instruction_file is empty: %s" % path)
            return value, "file:%s" % path

        if rospy.has_param("~instruction"):
            value = str(rospy.get_param("~instruction")).strip()
            if not value:
                raise ValueError("~instruction is present but empty")
            return value, "rosparam:~instruction"

        return self._default_instruction(), "builtin:scene_only_v1"

    def _request_context(self, frame: int) -> str:
        model_names = {
            0: "Static (near-zero displacement)",
            1: "GRW (locally irregular or maneuvering motion)",
            2: "CV (approximately constant short-horizon velocity)",
        }
        candidates = [
            "%d=%s" % (
                model_id,
                model_names.get(model_id, "configured motion model"),
            )
            for model_id in self.allowed_model_ids
        ]
        return (
            "%s\nframe=%d\ntarget_type=%s\ncandidate_motion_models=%s"
            % (
                self.instruction,
                frame,
                self.target_type,
                "; ".join(candidates),
            )
        )

    def _parse_descriptor_decision(
        self, obj: Dict[str, Any], raw: str, model_name: str
    ) -> Decision:
        active_modes = _parse_int_list(obj.get("active_modes", obj.get("modes", [])))
        excluded_modes = _parse_int_list(obj.get("excluded_modes", []))
        prior = _parse_float_list(obj.get("prior", []))
        confidence = float(obj.get("confidence", 0.0))
        reason = str(obj.get("reason", "")).strip() or "n/a"

        if not active_modes and "model_id" in obj:
            active_modes = [int(obj.get("model_id"))]
        if active_modes and not prior:
            prior = [1.0 / float(len(active_modes)) for _ in active_modes]

        if len(active_modes) != len(prior):
            raise RuntimeError(
                "descriptor response must provide active_modes and prior with "
                "matching lengths"
            )
        if not active_modes:
            raise RuntimeError("descriptor response must provide active_modes")

        allowed = set(self.allowed_model_ids)
        for mode_id in active_modes + excluded_modes:
            if mode_id not in allowed:
                raise RuntimeError(
                    f"mode_id={mode_id} is outside allowed_model_ids={self.allowed_model_ids}"
                )

        prior = _normalize_probs(prior)
        dominant_idx = max(range(len(active_modes)), key=lambda i: prior[i])
        dominant_model_id = active_modes[dominant_idx]
        confidence = max(0.0, min(1.0, confidence))
        return Decision(
            confidence=confidence,
            reason=reason,
            raw_content=raw,
            used_model=model_name,
            model_id=dominant_model_id,
            response_mode="mode_descriptor",
            active_modes=active_modes,
            excluded_modes=sorted(set(excluded_modes)),
            prior=prior,
            descriptor_payload=obj,
        )

    def _parse_single_model_decision(
        self, obj: Dict[str, Any], raw: str, model_name: str
    ) -> Decision:
        model_id = int(obj.get("model_id"))
        confidence = float(obj.get("confidence", 0.0))
        reason = str(obj.get("reason", "")).strip() or "n/a"
        if model_id < 0 or model_id > 2:
            raise RuntimeError(f"invalid model_id={model_id} (expected 0..2)")
        if model_id not in set(self.allowed_model_ids):
            raise RuntimeError(
                f"model_id={model_id} is outside allowed_model_ids={self.allowed_model_ids}"
            )
        return Decision(
            confidence=max(0.0, min(1.0, confidence)),
            reason=reason,
            raw_content=raw,
            used_model=model_name,
            model_id=model_id,
            response_mode="single_model",
        )

    def _infer(self, frame: int, img: CompressedImage) -> Decision:
        api_key = os.environ.get(self.api_key_env, "").strip()
        if not api_key:
            raise RuntimeError(f"missing API key env var: {self.api_key_env}")

        b64 = base64.b64encode(bytes(img.data)).decode("ascii")
        data_url = f"data:image/jpeg;base64,{b64}"

        url = f"{self.api_base}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        models_to_try = [self.model] + self.fallback_models
        errors: List[str] = []

        for model_name in models_to_try:
            payload: Dict[str, Any] = {
                "model": model_name,
                "temperature": 0.0,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": data_url}},
                            {
                                "type": "text",
                                "text": self._request_context(frame),
                            },
                        ],
                    }
                ],
            }
            if "qwen3." in model_name.lower():
                payload["enable_thinking"] = self.enable_thinking

            model_errors: List[str] = []
            for attempt in range(1, self.request_max_attempts + 1):
                try:
                    data = _http_post_json(
                        url=url,
                        headers=headers,
                        payload=payload,
                        timeout_sec=self.timeout_sec,
                    )
                    content = data["choices"][0]["message"]["content"]
                    raw = str(content)
                    cleaned = _strip_code_fences(raw)
                    json_blob = _extract_first_json_object(cleaned)
                    if json_blob is None:
                        raise RuntimeError(f"no JSON found in response: {raw[:200]}")
                    obj = _load_response_object(json_blob)
                    if self.response_mode == "mode_descriptor":
                        decision = self._parse_descriptor_decision(obj, raw, model_name)
                    else:
                        decision = self._parse_single_model_decision(obj, raw, model_name)
                    if model_name != self.model:
                        rospy.logwarn(
                            "VLM fallback model used: primary=%s fallback=%s frame=%d",
                            self.model,
                            model_name,
                            frame,
                        )
                    return decision
                except Exception as exc:
                    emsg = str(exc)
                    model_errors.append(
                        f"attempt {attempt}/{self.request_max_attempts}: {emsg}"
                    )
                    retryable = _is_retryable_vlm_error(emsg)
                    quota_or_missing = (
                        ("http 403" in emsg.lower())
                        or ("allocationquota" in emsg.lower())
                        or ("not found" in emsg.lower())
                    )
                    if retryable and attempt < self.request_max_attempts:
                        sleep_sec = self.request_retry_backoff_sec * float(attempt)
                        rospy.logwarn(
                            "VLM request failed (%s attempt %d/%d frame=%d), "
                            "retrying in %.1fs: %s",
                            model_name,
                            attempt,
                            self.request_max_attempts,
                            frame,
                            sleep_sec,
                            emsg[:220],
                        )
                        time.sleep(sleep_sec)
                        continue
                    if quota_or_missing or retryable:
                        rospy.logwarn(
                            "VLM model failed (%s), trying next fallback if any: %s",
                            model_name,
                            emsg[:220],
                        )
                        break
                    raise
            if model_errors:
                errors.append(f"{model_name}: " + " | ".join(model_errors))

        raise RuntimeError("all VLM models failed: " + " | ".join(errors))


def main() -> None:
    rospy.init_node("vlm_motion_model_selector")
    node = VLMMotionModelSelector()
    rospy.loginfo("logging to %s", node.log_csv_path)
    rospy.spin()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
