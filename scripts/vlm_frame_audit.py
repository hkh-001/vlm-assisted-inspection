"""First-pass visual audit of candidate frames with the baseline VLM.

Not an evaluation run: each frame gets a structured description (visible
objects, size estimates, position, passage intrusion, co-occurrence, door
state) to support human visual confirmation.  Outputs go to a jsonl plus a
compact CSV summary.  Credentials are read only from CM_API_* environment
variables, matching the project convention.

Usage:
    python3 scripts/vlm_frame_audit.py --images DIR [--out DIR]
"""
import argparse
import base64
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_probe.config import _load_image
from qwen_probe.runner import _backoff_delay
from qwen_probe.transport import OpenAITransport, TransportError

DEFAULT_MODEL = "DeepSeek-V4.1-Flash-1017-Event"
CONFIRMED_HTTP_BASE = "http://146.56.202.69:13000"

AUDIT_PROMPT = """你是图像初查助手。按图回答下列问题，只输出一个合法 JSON 对象，不要输出其他内容。

{
  "scene": "一句话描述场景（通道/走廊/大厅，主要物体与位置）",
  "objects": [
    {
      "kind": "box|cable|debris|screws|tape|door|other",
      "visible": true 或 false,
      "size_px": "目标大致像素尺寸，如 40x90，无法估计填 null",
      "position": "画面方位（上/下/左/右/中/远/近）+ 距镜头大致米数",
      "intrudes": "是否侵入或占用通行区域：true/false/null",
      "note": "一句话证据描述"
    }
  ],
  "small_far": "画面占比很小（约 2% 以下）或距离 3 米以上的线缆、纸箱等目标是否存在：描述证据与位置；没有填 null",
  "door_state": "画面中有门时：门在画面中的位置、可见的开/关状态及依据（门扇、门框、缝隙）；没有门或看不清填 null",
  "uncertain": false
}

要求：size_px 给出估计数字；只描述画面内可见内容，不推断图外状态；一张图可列出多个 objects。"""


def parse_json(text):
    """Extract a JSON object from a model reply, tolerating code fences."""
    stripped = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", stripped, re.S)
    if fence:
        stripped = fence.group(1).strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", stripped, re.S)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    return None


def audit_frame(transport, model, prompt, image_path, timeout):
    image = _load_image(str(image_path), 10.0, Path.cwd())
    url = f"data:{image.mime};base64,{base64.b64encode(image.data).decode('ascii')}"
    attempts = []
    for index in range(2):
        start = time.monotonic()
        try:
            response = transport.create_image(model, prompt, url, 0.0, None)
        except TransportError as exc:
            attempts.append({"kind": exc.kind, "http_status": exc.status_code})
            if not exc.retryable or index == 1:
                return None, attempts
            time.sleep(_backoff_delay(index + 1, exc.retry_after_s))
            continue
        attempts.append({"kind": None})
        return response.content or "", attempts
    return None, attempts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True,
                        help="directory of jpgs, or a CSV with an 'image' column")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    api_base = os.environ.get("CM_API_BASE", "").strip()
    api_key = os.environ.get("CM_API_KEY", "").strip()
    model = os.environ.get("CM_MODEL_ID", "").strip() or DEFAULT_MODEL
    if not api_base or not api_key:
        parser.error("CM_API_BASE 或 CM_API_KEY 未设置")
    allowed = {CONFIRMED_HTTP_BASE, CONFIRMED_HTTP_BASE + "/v1"}
    if api_base.startswith("http://") and api_base.rstrip("/") not in allowed:
        parser.error("拒绝通过非 HTTPS 连接发送密钥；如平台仅支持 HTTP，请先书面确认")

    if args.images.suffix == ".csv":
        with args.images.open(encoding="utf-8-sig", newline="") as stream:
            frames = [(row["image"], args.images.parent / row["image"])
                      for row in csv.DictReader(stream) if row.get("image")]
    else:
        frames = sorted((p.name, p) for p in args.images.glob("*.jpg"))
    if not frames:
        parser.error("没有可用的图片")

    transport = OpenAITransport(api_base, api_key, 120)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with (args.out / "vlm_audit.jsonl").open("w", encoding="utf-8") as stream:
        for index, (name, path) in enumerate(frames, 1):
            content, attempts = audit_frame(transport, model, AUDIT_PROMPT, path, 120)
            parsed = parse_json(content) if content else None
            row = {
                "image": name, "parse_ok": parsed is not None,
                "parsed": parsed, "error_kind": attempts[-1]["kind"] if attempts else None,
            }
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            rows.append(row)
            print(f"[{index}/{len(frames)}] {name}: "
                  f"{'parsed' if parsed else 'parse-failed'} "
                  f"{len(attempts)} attempt(s)", flush=True)

    with (args.out / "vlm_audit_summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image", "scene", "objects", "small_far", "door_state"])
        for row in rows:
            data = row["parsed"] or {}
            objects = json.dumps([
                {key: obj.get(key) for key in ("kind", "visible", "size_px", "position",
                                               "intrudes", "note")}
                for obj in (data.get("objects") or []) if obj.get("visible") is not False
            ], ensure_ascii=False)
            writer.writerow([row["image"], data.get("scene", ""), objects,
                             data.get("small_far", ""), data.get("door_state", "")])
    failed = sum(not row["parse_ok"] for row in rows)
    print(f"done: {len(rows)} frames, {failed} parse failures")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
