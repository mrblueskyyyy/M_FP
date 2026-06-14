#!/usr/bin/env python3
import argparse
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

import requests

DEFAULT_INPUT = "/data/shengkang/.virtualenvs/factual_premise/results/fine-tuning_instruction_dataset_v1_minimal_fp_validated_qwen3_6_flash.json"
DEFAULT_OUTPUT = "/data/shengkang/.virtualenvs/factual_premise/results/fine-tuning_instruction_dataset_v1_minimal_fp_repaired_validated_qwen3_6_flash.json"
DEFAULT_LOG = "/data/shengkang/.virtualenvs/factual_premise/logs/mfp_repair_qwen3_6_flash.jsonl"
DEFAULT_ERROR_LOG = "/data/shengkang/.virtualenvs/factual_premise/logs/mfp_repair_errors_qwen3_6_flash.jsonl"
DEFAULT_SKIP_LOG = "/data/shengkang/.virtualenvs/factual_premise/logs/mfp_repair_skipped_qwen3_6_flash.jsonl"
DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen3.6-flash"
VALID_LABELS = ("SUFFICIENT", "INSUFFICIENT")

REPAIR_PROMPT_TEMPLATE = """你是一个 Minimal Fact Premise 修复器。

当前给定的 m_fp 已被 factual grounding 验证器判断为 INSUFFICIENT。
你的任务是：
在不使用外部知识的前提下，
仅从 Candidate Premises 中选择必要事实，
对 Current m_fp 进行最小修复，
使修复后的 m_fp 足以支持 Correct Answer。

请严格遵循以下规则：

1. 只能从 Candidate Premises 中选择 premise；
2. 禁止加入 Candidate Premises 之外的新知识；
3. 优先保留 Current m_fp 中仍然有用的 premise；
4. 如果 Current m_fp 中存在明显无关、重复或低价值 premise，可以删除；
5. 只补充使答案从 INSUFFICIENT 变为 SUFFICIENT 所必需的 premise；
6. 不允许为了保险而加入冗余背景知识；
7. 不允许加入定义性、低相关或仅重复题干内容的 premise；
8. 优先选择：
   - 能直接支持 Correct Answer 的 premise；
   - 或能排除关键错误选项的 premise；
9. 修复后的 m_fp 应尽可能少；
10. 如果加入 1 条 premise 已足够，则不要加入第 2 条；
11. 如果加入 2 条 premise 已足够，则不要加入第 3 条；
12. 修复后的 m_fp 通常应控制在 2~6 条；
13. 只有在确实必要时，才允许超过原始 Current m_fp 的数量；
14. 不输出推理过程；
15. 不输出答案选项；
16. 仅输出 JSON。

Question:
{Q}

Correct Answer:
{predicted_label}

Candidate Premises:
{candidate_fp}

Current m_fp:
{m_fp}

输出格式：
{{
  "m_fp": [
    "...",
    "...",
    "..."
  ]
}}
"""

REPAIR_RETRY_PROMPT_TEMPLATE = """上一次修复后的 m_fp 仍然被验证为 INSUFFICIENT，或输出不符合要求。
问题：{reason}

请重新修复 Current m_fp。
必须只从 Candidate Premises 中选择 premise，输出 2~6 条足以支持 Correct Answer 的 m_fp，并仅输出 JSON 对象。

Question:
{Q}

Correct Answer:
{predicted_label}

Candidate Premises:
{candidate_fp}

Current m_fp:
{m_fp}

输出格式：
{{
  "m_fp": [
    "...",
    "..."
  ]
}}
"""

VALIDATION_PROMPT_TEMPLATE = """你是一个 factual grounding 验证器。
请判断：
给定的 factual premises 是否足以支持回答问题。
要求：
1. 不允许使用外部知识；
2. 只能依据 provided premises；
3. 如果 premise 不足以支持正确答案，输出 INSUFFICIENT；
4. 如果 premise 足够，输出 SUFFICIENT；
5. 不允许进行额外常识补充；
Question:
{Q}
Selected Premises:
{selected_fp}
Correct Answer:
{predicted_label}
"""

VALIDATION_REPAIR_PROMPT_TEMPLATE = """上一次输出不符合要求。
问题：{reason}
请只输出一个标签：SUFFICIENT 或 INSUFFICIENT。不要输出解释、标点、Markdown 或额外文本。
Question:
{Q}
Selected Premises:
{selected_fp}
Correct Answer:
{predicted_label}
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
        text = re.sub(r"^```(?:text|json)?\s*", "", text, flags=re.I)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def normalize_mfp(value):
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


def parse_mfp(text):
    text = strip_code_fence(text)
    try:
        return normalize_mfp(json.loads(text))
    except json.JSONDecodeError:
        pass
    object_match = re.search(r"\{.*\}", text, flags=re.S)
    if object_match:
        try:
            return normalize_mfp(json.loads(object_match.group(0)))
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
                    return normalize_mfp(json.loads(text[start:i + 1]))
    raise ValueError("Unclosed JSON array")


def parse_label(text):
    cleaned = strip_code_fence(text).strip().upper()
    cleaned = cleaned.strip('"\'` \t\r\n。；;,.')
    if cleaned in VALID_LABELS:
        return cleaned
    matches = re.findall(r"\b(?:IN)?SUFFICIENT\b", cleaned)
    if len(matches) == 1:
        return "INSUFFICIENT" if matches[0] == "INSUFFICIENT" else "SUFFICIENT"
    if "INSUFFICIENT" in cleaned and "SUFFICIENT" not in cleaned.replace("INSUFFICIENT", ""):
        return "INSUFFICIENT"
    raise ValueError(f"Cannot parse validation label from output: {text[:200]}")


def validate_mfp(premises, candidates):
    warnings = []
    if not 2 <= len(premises) <= 6:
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


def repair_mfp(item, current_mfp, reason, args, api_key):
    candidate_fp = item.get("FP")
    candidate_fp_json = json.dumps(candidate_fp, ensure_ascii=False, indent=2)
    current_mfp_json = json.dumps(current_mfp, ensure_ascii=False, indent=2)
    template = REPAIR_RETRY_PROMPT_TEMPLATE if reason else REPAIR_PROMPT_TEMPLATE
    prompt_kwargs = {
        "Q": item.get("Q", ""),
        "predicted_label": item.get("predicted_label", ""),
        "candidate_fp": candidate_fp_json,
        "m_fp": current_mfp_json,
    }
    if reason:
        prompt_kwargs["reason"] = reason
    started = time.time()
    response_json = call_chat_completion(
        args.base_url,
        args.model,
        api_key,
        template.format(**prompt_kwargs),
        args.repair_temperature,
        args.timeout,
        args.extra_body,
    )
    elapsed = round(time.time() - started, 3)
    raw_content = extract_content(response_json)
    repaired = parse_mfp(raw_content)
    warnings = validate_mfp(repaired, candidate_fp)
    return repaired, warnings, elapsed, raw_content


def validate_sufficiency(item, candidate_mfp, args, api_key):
    selected_fp = json.dumps(candidate_mfp, ensure_ascii=False, indent=2)
    prompt = VALIDATION_PROMPT_TEMPLATE.format(
        Q=item.get("Q", ""),
        selected_fp=selected_fp,
        predicted_label=item.get("predicted_label", ""),
    )
    last_reason = ""
    for attempt in range(1, args.validation_retries + 2):
        if attempt > 1:
            prompt = VALIDATION_REPAIR_PROMPT_TEMPLATE.format(
                reason=last_reason,
                Q=item.get("Q", ""),
                selected_fp=selected_fp,
                predicted_label=item.get("predicted_label", ""),
            )
        started = time.time()
        response_json = call_chat_completion(
            args.base_url,
            args.model,
            api_key,
            prompt,
            args.validation_temperature,
            args.timeout,
            args.extra_body,
        )
        elapsed = round(time.time() - started, 3)
        raw_content = extract_content(response_json)
        try:
            return parse_label(raw_content), attempt, elapsed, raw_content
        except ValueError as exc:
            if attempt == args.validation_retries + 1:
                raise
            last_reason = str(exc)
            time.sleep(min(args.retry_delay * attempt, 10))
    raise RuntimeError("unreachable")


def repair_until_sufficient(item, args, api_key):
    current_mfp = item.get("m_fp")
    rounds = []
    reason = ""
    for round_idx in range(1, args.max_rounds + 1):
        repaired_mfp, repair_warnings, repair_elapsed, repair_raw = repair_mfp(item, current_mfp, reason, args, api_key)
        label = "INSUFFICIENT"
        validation_attempt = 0
        validation_elapsed = 0
        validation_raw = ""
        if repair_warnings:
            reason = "; ".join(repair_warnings)
        else:
            label, validation_attempt, validation_elapsed, validation_raw = validate_sufficiency(item, repaired_mfp, args, api_key)
            reason = "validated_as_INSUFFICIENT" if label == "INSUFFICIENT" else ""
        rounds.append({
            "round": round_idx,
            "m_fp": repaired_mfp,
            "m_fp_count": len(repaired_mfp),
            "repair_warnings": repair_warnings,
            "repair_elapsed_sec": repair_elapsed,
            "repair_raw_content": repair_raw,
            "validation_label": label,
            "validation_attempt": validation_attempt,
            "validation_elapsed_sec": validation_elapsed,
            "validation_raw_content": validation_raw,
        })
        if not repair_warnings and label == "SUFFICIENT":
            return repaired_mfp, "SUFFICIENT", rounds
        current_mfp = repaired_mfp
        time.sleep(args.round_delay)
    return current_mfp, "INSUFFICIENT", rounds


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
    parser = argparse.ArgumentParser(description="Repair INSUFFICIENT m_fp and validate each repair.")
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--log", default=DEFAULT_LOG)
    parser.add_argument("--error-log", default=DEFAULT_ERROR_LOG)
    parser.add_argument("--skip-log", default=DEFAULT_SKIP_LOG)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--api-key-env", default="DASHSCOPE_API_KEY")
    parser.add_argument("--repair-temperature", type=float, default=0.1)
    parser.add_argument("--validation-temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--validation-retries", type=int, default=1)
    parser.add_argument("--retry-delay", type=float, default=2.0)
    parser.add_argument("--round-delay", type=float, default=0.2)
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
    already_repaired = sum(1 for item in data if item.get("m_fp_repair_status") in VALID_LABELS)
    insufficient = sum(1 for item in data if item.get("m_fp_validation") == "INSUFFICIENT")
    print(f"[{now_iso()}] loaded={loaded_from} total={total} insufficient={insufficient} existing_repair_status={already_repaired}", flush=True)

    processed = 0
    saved_since = 0
    for index, item in enumerate(data):
        item_id = item.get("id", index + 1)
        if args.start_id is not None and item_id < args.start_id:
            continue
        if args.limit is not None and processed >= args.limit:
            break
        if item.get("m_fp_validation") != "INSUFFICIENT":
            continue
        if not args.overwrite and item.get("m_fp_repair_status") in VALID_LABELS:
            continue
        if not (isinstance(item.get("FP"), list) and item.get("FP")):
            append_jsonl(args.skip_log, {"time": now_iso(), "id": item_id, "reason": "missing_or_empty_FP"})
            continue
        if not (isinstance(item.get("m_fp"), list) and item.get("m_fp")):
            append_jsonl(args.skip_log, {"time": now_iso(), "id": item_id, "reason": "missing_or_empty_m_fp"})
            continue

        original_mfp = list(item.get("m_fp"))
        try:
            repaired_mfp, label, rounds = repair_until_sufficient(item, args, api_key)
            item["m_fp"] = repaired_mfp
            item["m_fp_validation"] = label
            item["m_fp_repair_status"] = label
            item["m_fp_repair_rounds"] = len(rounds)
            processed += 1
            saved_since += 1
            append_jsonl(args.log, {
                "time": now_iso(),
                "id": item_id,
                "original_m_fp_count": len(original_mfp),
                "repaired_m_fp_count": len(repaired_mfp),
                "final_label": label,
                "rounds": rounds,
            })
            print(f"[{now_iso()}] id={item_id} repaired_label={label} rounds={len(rounds)} m_fp_count={len(repaired_mfp)}", flush=True)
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
    final_repaired = sum(1 for item in data if item.get("m_fp_repair_status") in VALID_LABELS)
    final_sufficient = sum(1 for item in data if item.get("m_fp_validation") == "SUFFICIENT")
    final_insufficient = sum(1 for item in data if item.get("m_fp_validation") == "INSUFFICIENT")
    print(f"[{now_iso()}] done processed={processed} repair_status={final_repaired} sufficient={final_sufficient} insufficient={final_insufficient} output={args.output}", flush=True)


if __name__ == "__main__":
    main()
