#!/usr/bin/env python3
import argparse
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

import requests

DEFAULT_INPUT = "/data/shengkang/.virtualenvs/factual_premise/results/fine-tuning_instruction_dataset_v1_candidate_fp_qwen3_6_flash.json"
DEFAULT_OUTPUT = "/data/shengkang/.virtualenvs/factual_premise/results/fine-tuning_instruction_dataset_v1_minimal_fp_qwen3_6_flash.json"
DEFAULT_LOG = "/data/shengkang/.virtualenvs/factual_premise/logs/minimal_fp_generation_qwen3_6_flash.jsonl"
DEFAULT_ERROR_LOG = "/data/shengkang/.virtualenvs/factual_premise/logs/minimal_fp_errors_qwen3_6_flash.jsonl"
DEFAULT_SKIP_LOG = "/data/shengkang/.virtualenvs/factual_premise/logs/minimal_fp_skipped_qwen3_6_flash.jsonl"
DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen3.6-flash"

PROMPT_TEMPLATE = """你是一个 Minimal Fact Premise（MFP）抽取器。
你的任务是：
在已知正确答案的前提下，
从候选 factual premises 中，
筛选出“支持该答案成立所需的最小充分事实集合”。
注意：
你的目标不是选择“最相关”的 premise，
而是选择：
- 必要的；
- 不可替代的；
- 非冗余的；
- 足以支持正确答案成立的 factual premises。
请严格遵循以下规则：
1. 仅保留支持正确答案所必需的 premise；
2. 如果删除某条 premise 后，
   正确答案仍然能够被稳定支持，
   则该 premise 不应保留；
3. 禁止保留语义重复或高度重叠的 premise；
4. 删除背景知识、定义性知识、低相关知识；
5. 删除仅重复题干内容的 premise；
6. 优先保留：
   - 能直接支持正确答案的 premise；
   - 或能够排除关键错误选项的 premise；
7. premise 应尽可能原子化与简洁；
8. 禁止加入新的知识；
9. premise 数量应尽可能少。
   通常为2~5条。
   如果更少 premise 已足够支持答案，
   则禁止增加额外 premise；
10. 不输出推理过程；
11. 仅输出 JSON。
Question:
{Q}
Correct Answer:
{A}
Candidate Premises:
{candidate_fp}
输出格式：
{{
  "m_fp": [
    "...",
    "...",
    "..."
  ]
}}
"""

REPAIR_PROMPT_TEMPLATE = """上一次输出不符合要求。
问题：{reason}
请只从候选 factual premises 中选择 2~5 条 premise，并仅输出如下 JSON 对象，不要输出解释、Markdown 或额外文本：
{{
  "m_fp": [
    "...",
    "..."
  ]
}}
Question:
{Q}
Correct Answer:
{A}
Candidate Premises:
{candidate_fp}
"""


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


def atomic_write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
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


def parse_minimal_fp(text):
    text = strip_code_fence(text)
    try:
        value = json.loads(text)
        return normalize_minimal_fp(value)
    except json.JSONDecodeError:
        pass

    object_match = re.search(r"\{.*\}", text, flags=re.S)
    if object_match:
        try:
            return normalize_minimal_fp(json.loads(object_match.group(0)))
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
                    return normalize_minimal_fp(json.loads(text[start:i + 1]))
    raise ValueError("Unclosed JSON array")


def normalize_minimal_fp(value):
    if isinstance(value, dict):
        for key in ("m_fp", "minimal_fp", "FP", "premises"):
            if isinstance(value.get(key), list):
                value = value[key]
                break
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


def validate_minimal_fp(premises, candidates):
    warnings = []
    if not 2 <= len(premises) <= 5:
        warnings.append(f"premise_count={len(premises)}")
    candidate_set = {str(item).strip() for item in candidates if str(item).strip()}
    for idx, premise in enumerate(premises, 1):
        if premise not in candidate_set:
            warnings.append(f"premise_{idx}_not_in_candidate_fp")
    if len(set(premises)) != len(premises):
        warnings.append("duplicate_premises")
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
        raise RuntimeError(f"HTTP {response.status_code}: {response.text[:1000]}")
    return response.json()


def generate_one(item, args, api_key):
    candidate_fp = item.get("FP")
    candidate_fp_json = json.dumps(candidate_fp, ensure_ascii=False, indent=2)
    prompt = PROMPT_TEMPLATE.format(
        Q=item.get("Q", ""),
        candidate_fp=candidate_fp_json,
        A=item.get("predicted_label", ""),
    )
    last_reason = ""
    for attempt in range(1, args.max_retries + 2):
        if attempt > 1:
            prompt = REPAIR_PROMPT_TEMPLATE.format(
                reason=last_reason,
                Q=item.get("Q", ""),
                candidate_fp=candidate_fp_json,
                A=item.get("predicted_label", ""),
            )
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
        premises = parse_minimal_fp(content)
        warnings = validate_minimal_fp(premises, candidate_fp)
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


def load_data(input_path, output_path):
    output = Path(output_path)
    if output.exists():
        return json.loads(output.read_text(encoding="utf-8")), "output"
    return json.loads(Path(input_path).read_text(encoding="utf-8")), "input"


def main():
    parser = argparse.ArgumentParser(description="Generate minimal factual premises from candidate FP.")
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--log", default=DEFAULT_LOG)
    parser.add_argument("--error-log", default=DEFAULT_ERROR_LOG)
    parser.add_argument("--skip-log", default=DEFAULT_SKIP_LOG)
    parser.add_argument("--field", default="m_fp")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--api-key-env", default="DASHSCOPE_API_KEY")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--retry-delay", type=float, default=2.0)
    parser.add_argument("--delay", type=float, default=0.2)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--start-id", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--extra-body", default=None, help="Extra JSON object merged into request payload.")
    args = parser.parse_args()
    args.extra_body = parse_extra_body(args.extra_body)

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise SystemExit(f"Missing API key env var: {args.api_key_env}")

    data, loaded_from = load_data(args.input, args.output)
    if not isinstance(data, list):
        raise SystemExit("Input/output JSON must be a list")

    total = len(data)
    completed = sum(1 for item in data if isinstance(item.get(args.field), list) and item.get(args.field))
    print(f"[{now_iso()}] loaded={loaded_from} total={total} existing_{args.field}={completed}", flush=True)

    processed = 0
    saved_since = 0
    for index, item in enumerate(data):
        item_id = item.get("id", index + 1)
        if args.start_id is not None and item_id < args.start_id:
            continue
        if args.limit is not None and processed >= args.limit:
            break
        if not args.overwrite and isinstance(item.get(args.field), list) and item.get(args.field):
            continue

        candidate_fp = item.get("FP")
        if not (isinstance(candidate_fp, list) and candidate_fp):
            append_jsonl(args.skip_log, {
                "time": now_iso(),
                "id": item_id,
                "reason": "missing_or_empty_FP",
            })
            continue

        try:
            premises, warnings, attempt, elapsed, raw_content = generate_one(item, args, api_key)
            item[args.field] = premises
            processed += 1
            saved_since += 1
            append_jsonl(args.log, {
                "time": now_iso(),
                "id": item_id,
                "field": args.field,
                "count": len(premises),
                "warnings": warnings,
                "attempt": attempt,
                "elapsed_sec": elapsed,
                "raw_content": raw_content,
            })
            print(f"[{now_iso()}] id={item_id} {args.field}_count={len(premises)} warnings={len(warnings)}", flush=True)
        except Exception as exc:
            processed += 1
            saved_since += 1
            append_jsonl(args.error_log, {
                "time": now_iso(),
                "id": item_id,
                "error": str(exc),
                "error_type": type(exc).__name__,
            })
            print(f"[{now_iso()}] id={item_id} ERROR {type(exc).__name__}: {exc}", flush=True)

        if saved_since >= args.save_every:
            atomic_write_json(args.output, data)
            saved_since = 0
        if args.delay > 0:
            time.sleep(args.delay)

    if saved_since:
        atomic_write_json(args.output, data)
    final_completed = sum(1 for item in data if isinstance(item.get(args.field), list) and item.get(args.field))
    print(f"[{now_iso()}] done processed={processed} final_{args.field}={final_completed}/{total} output={args.output}", flush=True)


if __name__ == "__main__":
    main()
