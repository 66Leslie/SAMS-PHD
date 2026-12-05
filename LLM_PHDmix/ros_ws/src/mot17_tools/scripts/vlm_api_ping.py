#!/usr/bin/env python3
import argparse
import base64
import binascii
import json
import os
import struct
import sys
import zlib
from typing import Any, Dict, List


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + chunk_type
        + data
        + struct.pack(">I", binascii.crc32(chunk_type + data) & 0xFFFFFFFF)
    )


def _make_solid_png(width: int = 32, height: int = 32, rgba: bytes = b"\x00\x00\x00\x00") -> bytes:
    if width <= 0 or height <= 0:
        raise ValueError("width/height must be > 0")
    if len(rgba) != 4:
        raise ValueError("rgba must be 4 bytes")

    # Build raw scanlines: each row = filter(0) + RGBA pixels.
    row = b"\x00" + (rgba * width)
    raw = row * height
    compressed = zlib.compress(raw)

    signature = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)  # 8-bit, RGBA
    return signature + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", compressed) + _png_chunk(b"IEND", b"")


def _http_post_json(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout_sec: float) -> Dict[str, Any]:
    try:
        import requests  # type: ignore
    except Exception:
        requests = None

    body = json.dumps(payload).encode("utf-8")
    if requests is not None:
        r = requests.post(url, headers=headers, data=body, timeout=timeout_sec)
        if r.status_code < 200 or r.status_code >= 300:
            raise RuntimeError(f"http {r.status_code}: {r.text[:300]}")
        return r.json()

    import urllib.request

    req = urllib.request.Request(url=url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw)
    except Exception as e:
        raise RuntimeError(f"http error: {e}")


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-base", default=os.environ.get("VLM_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1"))
    ap.add_argument("--model", default=os.environ.get("VLM_MODEL", "qwen3.8-flash"))
    ap.add_argument("--api-key-env", default="DASHSCOPE_API_KEY")
    ap.add_argument("--timeout-sec", type=float, default=25.0)
    args = ap.parse_args(argv)

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        print(f"missing env var {args.api_key_env}", file=sys.stderr)
        return 2

    api_base = str(args.api_base).rstrip("/")
    url = f"{api_base}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    png = _make_solid_png(width=32, height=32, rgba=b"\x00\x00\x00\x00")
    data_url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    payload: Dict[str, Any] = {
        "model": args.model,
        "temperature": 0.0,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": "Reply with ONLY JSON: {\"ok\": true}"},
                ],
            }
        ],
    }

    data = _http_post_json(url=url, headers=headers, payload=payload, timeout_sec=float(args.timeout_sec))
    try:
        content = data["choices"][0]["message"]["content"]
    except Exception:
        print(f"unexpected response shape: keys={list(data.keys())}", file=sys.stderr)
        return 3

    print("OK: request succeeded")
    print(f"model={args.model}")
    print(f"content={str(content)[:200]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
