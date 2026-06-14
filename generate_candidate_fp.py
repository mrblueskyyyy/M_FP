#!/usr/bin/env python3
import argparse
import json
import os
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import requests

DEFAULT_INPUT = "/data/shengkang/.virtualenvs/factual_premise/dataset/fine-tuning_instruction_dataset_v1.json"
DEFAULT_OUTPUT = "/data/shengkang/.virtualenvs/factual_premise/results/fine-tuning_instruction_dataset_v1_candidate_fp.json"
DEFAULT_LOG = "/data/shengkang/.virtualenvs/factual_premise/logs/candidate_fp_generation.jsonl"
DEFAULT_ERROR_LOG = "/data/shengkang/.virtualenvs/factual_premise/logs/candidate_fp_errors.jsonl"
DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen3.6-flash"
BANNED_WORDS = ("因此", "所以", "可见", "说明", "由此", "故", "综上", "可知", "表明", "意味着")

PROMPT_TEMPLATE = """你是一个 factual-premise 抽取器。
你的任务是：
根据问题与相关知识，生成“候选事实前提（candidate factual premises）”。
要求：
1. 每条 premise 必须是独立客观事实；
2. 不允许包含推理过程；
3. 不允许使用“因此、所以、可见、说明”等词；
4. 不允许直接回答问题；
5. 不允许生成 conclusion-oriented statement；
6. 每条 premise 必须脱离问题后依然成立；
7. 使用百科式、词典式表达；
8. 每条 premise 尽量简短；
9. 可以包含部分冗余；
10. 优先覆盖所有可能相关事实；
11. 输出 8~15 条 premise；
12. 输出 JSON 数组。
Q:
{Q}
K:
{K}
"""

REPAIR_PROMPT_TEMPLATE = """上一次输出不符合要求。
问题：{reason}
请只输出 8~15 条 factual premises 的 JSON 数组，不要输出解释、Markdown 或额外文本。
Q:
{Q}
K:
{K}
"""


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


def atomic_write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    tmp.replace(path)


def append_jsonl(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def extract_content(response_json):
    choices = response_json.get("choices") or []
    if not choices:
        raise ValueError("API response has no choices")
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                text = part.get("text") or part.get("content")
                if text:
                    parts.append(text)
            elif isinstance(part, str):
                parts.append(part)
        if parts:
            return "\n".join(parts)
    raise ValueError("Cannot extract text content from API response")


def strip_code_fence(text):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def find_json_array(text):
    text = strip_code_fence(text)
    try:
        value = json.loads(text)
        if isinstance(value, list):
            return value
        if isinstance(value, dict):
            for key in ("FP", "candidate_fp", "premises"):
                if isinstance(value.get(key), list):
                    return value[key]
    except json.JSONDecodeError:
        pass

    start = text.find("[")
    if start < 0:
        raise ValueError("No JSON array found")
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    return json.loads(text[start:i + 1])
    raise ValueError("Unclosed JSON array")


def normalize_premises(value):
    if not isinstance(value, list):
        raise ValueError("Parsed value is not a list")
    premises = []
    for item in value:
        if isinstance(item, str):
            premise = item.strip()
        elif isinstance(item, dict) and isinstance(item.get("text"), str):
            premise = item["text"].strip()
        else:
            raise ValueError("Premise item is not a string")
        if premise:
            premises.append(premise)
    return premises


def validate_premises(premises):
    warnings = []
    if not 8 <= len(premises) <= 15:
        warnings.append(f"premise_count={len(premises)}")
    for idx, premise in enumerate(premises, 1):
        hits = [w for w in BANNED_WORDS if w in premise]
        if hits:
            warnings.append(f"premise_{idx}_banned_words={','.join(hits)}")
    return warnings


def call_chat_completion(base_url, model, api_key, prompt, temperature, timeout, extra_body=None):
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
    }
    if extra_body:
        payload.update(extra_body)
    response = requests.post(
        url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=timeout,
    )
    if response.status_code >= 400:
        body = response.text[:1000]
        raise RuntimeError(f"HTTP {response.status_code}: {body}")
    return response.json()


def generate_one(item, args, api_key):
    prompt = PROMPT_TEMPLATE.format(Q=item["Q"], K=item["K"])
    last_reason = ""
    for attempt in range(1, args.max_retries + 2):
        if attempt > 1:
            prompt = REPAIR_PROMPT_TEMPLATE.format(reason=last_reason, Q=item["Q"], K=item["K"])
        started = time.time()
        response_json = call_chat_completion(
            args.base_url,
            args.model,
            api_key,
            prompt,
            args.temperature,
            args.timeout,
            args.extra_body,
        )
        elapsed = round(time.time() - started, 3)
        content = extract_content(response_json)
        premises = normalize_premises(find_json_array(content))
        warnings = validate_premises(premises)
        if not warnings or attempt == args.max_retries + 1:
            return premises, warnings, attempt, elapsed, content
        last_reason = "; ".join(warnings)
        time.sleep(min(args.retry_delay * attempt, 10))
    raise RuntimeError("unreachable")


def parse_extra_body(raw):
    if not raw:
        return None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"--extra-body is not valid JSON: {exc}")
    if not isinstance(value, dict):
        raise SystemExit("--extra-body must be a JSON object")
    return value


def main():
    parser = argparse.ArgumentParser(description="Generate candidate factual premises for Q-K dataset.")
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--log", default=DEFAULT_LOG)
    parser.add_argument("--error-log", default=DEFAULT_ERROR_LOG)
    parser.add_argument("--field", default="FP")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--api-key-env", default="DASHSCOPE_API_KEY")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--retry-delay", type=float, default=2.0)
    parser.add_argument("--delay", type=float, default=0.3)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--start-id", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--extra-body", default=None, help="Extra JSON object merged into request payload.")
    args = parser.parse_args()
    args.extra_body = parse_extra_body(args.extra_body)

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise SystemExit(f"Missing API key env var: {args.api_key_env}")

    input_path = Path(args.input)
    output_path = Path(args.output)
    if output_path.exists():
        data_path = output_path
        print(f"[{now_iso()}] resume from output: {output_path}", flush=True)
    else:
        data_path = input_path
        print(f"[{now_iso()}] read input: {input_path}", flush=True)

    with data_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise SystemExit("Input JSON must be a list")

    pending = []
    for idx, item in enumerate(data):
        if args.start_id is not None and int(item.get("id", -1)) < args.start_id:
            continue
        if not args.overwrite and isinstance(item.get(args.field), list) and item[args.field]:
            continue
        pending.append(idx)
        if args.limit is not None and len(pending) >= args.limit:
            break

    print(f"[{now_iso()}] total={len(data)} pending_selected={len(pending)} field={args.field}", flush=True)
    success = 0
    failed = 0

    for n, idx in enumerate(pending, 1):
        item = data[idx]
        item_id = item.get("id")
        try:
            premises, warnings, attempts, elapsed, content = generate_one(item, args, api_key)
            item[args.field] = premises
            success += 1
            append_jsonl(args.log, {
                "time": now_iso(),
                "id": item_id,
                "status": "success",
                "attempts": attempts,
                "elapsed_sec": elapsed,
                "premise_count": len(premises),
                "warnings": warnings,
            })
            print(f"[{now_iso()}] {n}/{len(pending)} id={item_id} ok count={len(premises)} warnings={len(warnings)}", flush=True)
        except Exception as exc:
            failed += 1
            append_jsonl(args.error_log, {
                "time": now_iso(),
                "id": item_id,
                "status": "failed",
                "error": repr(exc),
            })
            print(f"[{now_iso()}] {n}/{len(pending)} id={item_id} failed: {exc}", file=sys.stderr, flush=True)

        if n % args.save_every == 0 or n == len(pending):
            atomic_write_json(output_path, data)
            print(f"[{now_iso()}] saved: {output_path}", flush=True)

        if args.delay > 0 and n != len(pending):
            time.sleep(args.delay + random.random() * min(args.delay, 1.0))

    print(f"[{now_iso()}] done success={success} failed={failed} output={output_path}", flush=True)


if __name__ == "__main__":
    main()
