#!/usr/bin/env python3
import argparse
import json
import os
import re
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import requests

DEFAULT_INPUT = "/data/shengkang/.virtualenvs/factual_premise/benchmark/minimal_fp.json"
DEFAULT_OUTPUT = "/data/shengkang/.virtualenvs/factual_premise/logs/openai_compatible_three_mode_100.jsonl"
DEFAULT_SUMMARY = "/data/shengkang/.virtualenvs/factual_premise/logs/openai_compatible_three_mode_100_summary.json"
DEFAULT_URL = "https://openmuc.com/v1"
DEFAULT_MODEL_NAME = "gpt-5.2"

PROMPT_Q_ONLY_DIRECT = """你是一个严格的选择题回答器。请回答下面的选择题。

规则：
1. 不要输出推理过程；
2. 不要输出解释；
3. 不要使用搜索；
4. 不要使用思考模式；
5. 只输出一个大写选项字母，例如 A、B、C 或 D。

Question:
{Q}

只输出一个选项字母："""

PROMPT_Q_MFP_DIRECT = """你是一个严格的选择题回答器。请只依据 Question 和 Factual Premises 回答下面的选择题。

规则：
1. 只能使用 Factual Premises 中的事实和 Question 中给出的信息；
2. 不要使用外部知识；
3. 不要输出推理过程；
4. 不要输出解释；
5. 不要使用搜索；
6. 不要使用思考模式；
7. 只输出一个大写选项字母，例如 A、B、C 或 D。

Question:
{Q}

Factual Premises:
{m_fp}

只输出一个选项字母："""

PROMPT_Q_ONLY_COT = """你是一个选择题解题器。请回答下面的选择题。

规则：
1. 不要使用搜索；
2. 不要使用模型内置思考模式；
3. 可以在普通输出中给出简短逐步分析；
4. 最后一行必须写成：答案：X，其中 X 是一个大写选项字母。

Question:
{Q}
"""


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


def append_jsonl(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def normalize_base_url(url):
    return url.rstrip("/")


def extract_generated_text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        if isinstance(value.get("choices"), list) and value["choices"]:
            first = value["choices"][0]
            if isinstance(first, dict):
                message = first.get("message")
                if isinstance(message, dict):
                    content = message.get("content")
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
                if isinstance(first.get("text"), str):
                    return first["text"]
        for key in ("generated_text", "text", "response", "output", "content", "answer"):
            if isinstance(value.get(key), str):
                return value[key]
    return json.dumps(value, ensure_ascii=False)


def strip_prompt_echo(raw, prompt):
    text = raw.strip()
    prompt = prompt.strip()
    if text.startswith(prompt):
        text = text[len(prompt):].strip()
    return text


def parse_answer(text):
    cleaned = unicodedata.normalize("NFKC", text).strip().upper()
    final_matches = re.findall(r"答案\s*[:：]\s*([A-D])", cleaned)
    if final_matches:
        return final_matches[-1]
    cleaned_stripped = cleaned.strip('"\'` \t\r\n。；;,.，：:')
    if re.fullmatch(r"[A-D]", cleaned_stripped):
        return cleaned_stripped
    option_matches = re.findall(r"(?<![A-Z])([A-D])(?![A-Z])", cleaned)
    if option_matches:
        return option_matches[-1]
    raise ValueError(f"Cannot parse answer option from output: {text[:200]}")


def build_payload(args, prompt, max_tokens):
    payload = {
        "model": args.model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": max_tokens,
    }
    if args.reasoning_effort:
        payload["reasoning_effort"] = args.reasoning_effort
    if args.reasoning_summary:
        payload["reasoning"] = {"effort": args.reasoning_effort or "minimal", "summary": args.reasoning_summary}
    return payload


def post_chat(args, payload, api_key):
    response = requests.post(
        f"{normalize_base_url(args.url)}/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=args.timeout,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"HTTP {response.status_code}: {response.text[:1000]}")
    try:
        return response.json()
    except ValueError:
        return response.text


def call_generate(args, prompt, max_tokens):
    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing API key: set {args.api_key_env}")

    payload = build_payload(args, prompt, max_tokens)
    started = time.time()
    try:
        value = post_chat(args, payload, api_key)
    except RuntimeError as exc:
        text = str(exc)
        if args.retry_without_reasoning and ("reasoning" in text.lower() or "unsupported" in text.lower() or "unknown" in text.lower() or "unrecognized" in text.lower()):
            payload.pop("reasoning_effort", None)
            payload.pop("reasoning", None)
            value = post_chat(args, payload, api_key)
        else:
            raise
    elapsed = round(time.time() - started, 3)
    raw = extract_generated_text(value)
    return strip_prompt_echo(raw, prompt), elapsed


def run_mode(args, item, mode):
    if mode == "q_only_direct":
        prompt = PROMPT_Q_ONLY_DIRECT.format(Q=item.get("Q", ""))
        max_tokens = args.direct_max_tokens
    elif mode == "q_mfp_direct":
        prompt = PROMPT_Q_MFP_DIRECT.format(
            Q=item.get("Q", ""),
            m_fp=json.dumps(item.get("m_fp") or [], ensure_ascii=False, indent=2),
        )
        max_tokens = args.direct_max_tokens
    elif mode == "q_only_cot":
        prompt = PROMPT_Q_ONLY_COT.format(Q=item.get("Q", ""))
        max_tokens = args.cot_max_tokens
    else:
        raise ValueError(f"unknown mode: {mode}")

    try:
        raw, elapsed = call_generate(args, prompt, max_tokens)
    except Exception as exc:
        return {
            "answer": "REQUEST_ERROR",
            "raw_answer": "",
            "is_correct": False,
            "elapsed": None,
            "request_error": repr(exc),
        }

    parse_error = None
    try:
        answer = parse_answer(raw)
    except ValueError as exc:
        answer = "PARSE_ERROR"
        parse_error = str(exc)

    correct = answer == str(item.get("predicted_label", "")).strip().upper()
    result = {
        "answer": answer,
        "raw_answer": raw,
        "is_correct": correct,
        "elapsed": elapsed,
    }
    if parse_error:
        result["parse_error"] = parse_error
    return result


def load_jsonl_records(path):
    path = Path(path)
    if not path.exists():
        return []
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_summary(args, records, modes):
    by_mode = {}
    for mode in modes:
        correct = sum(1 for r in records if r["results"][mode]["is_correct"])
        by_mode[mode] = {
            "correct": correct,
            "total": len(records),
            "accuracy": round(correct / len(records), 4) if records else 0,
            "parse_errors": sum(1 for r in records if r["results"][mode].get("answer") == "PARSE_ERROR"),
            "request_errors": sum(1 for r in records if r["results"][mode].get("answer") == "REQUEST_ERROR"),
            "answer_distribution": dict(Counter(r["results"][mode]["answer"] for r in records)),
        }

    pattern_counts = Counter()
    ids_by_pattern = defaultdict(list)
    for r in records:
        pattern = tuple(mode for mode in modes if r["results"][mode]["is_correct"])
        pattern_key = "+".join(pattern) if pattern else "none_correct"
        pattern_counts[pattern_key] += 1
        ids_by_pattern[pattern_key].append(r["id"])

    by_knowledge_type = {}
    for knowledge_type in sorted({r.get("knowledge_type", "UNKNOWN") for r in records}):
        subset = [r for r in records if r.get("knowledge_type", "UNKNOWN") == knowledge_type]
        by_knowledge_type[knowledge_type] = {}
        for mode in modes:
            correct = sum(1 for r in subset if r["results"][mode]["is_correct"])
            by_knowledge_type[knowledge_type][mode] = {
                "correct": correct,
                "total": len(subset),
                "accuracy": round(correct / len(subset), 4) if subset else 0,
            }

    pair_agreement = {}
    for i, left in enumerate(modes):
        for right in modes[i + 1:]:
            agree = sum(1 for r in records if r["results"][left]["answer"] == r["results"][right]["answer"])
            both_correct = sum(1 for r in records if r["results"][left]["is_correct"] and r["results"][right]["is_correct"])
            pair_agreement[f"{left}__{right}"] = {
                "same_answer": agree,
                "same_answer_rate": round(agree / len(records), 4) if records else 0,
                "both_correct": both_correct,
            }

    return {
        "time": now_iso(),
        "model": args.model_name,
        "endpoint": args.url,
        "total": len(records),
        "request_options": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "direct_max_tokens": args.direct_max_tokens,
            "cot_max_tokens": args.cot_max_tokens,
            "reasoning_effort": args.reasoning_effort,
            "reasoning_summary": args.reasoning_summary,
            "retry_without_reasoning": args.retry_without_reasoning,
        },
        "modes": {
            "q_only_direct": "Only Q, direct answer, no chain-of-thought prompt.",
            "q_mfp_direct": "Q plus m_fp, direct answer, instructed to use only m_fp and Q.",
            "q_only_cot": "Only Q, prompt asks for brief step-by-step analysis; model thinking is minimized/disabled by API parameter when supported.",
        },
        "by_mode": by_mode,
        "by_knowledge_type": by_knowledge_type,
        "correctness_pattern_counts": dict(pattern_counts),
        "ids_by_pattern": dict(ids_by_pattern),
        "pair_agreement": pair_agreement,
    }


def main():
    parser = argparse.ArgumentParser(description="Run OpenAI-compatible three-mode tests.")
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--summary", default=DEFAULT_SUMMARY)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--direct-max-tokens", type=int, default=16)
    parser.add_argument("--cot-max-tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--delay", type=float, default=0.1)
    parser.add_argument("--reasoning-effort", default="minimal")
    parser.add_argument("--reasoning-summary", default=None)
    parser.add_argument("--retry-without-reasoning", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    end = args.start + args.limit if args.limit is not None else len(data)
    samples = data[args.start:end]
    modes = ["q_only_direct", "q_mfp_direct", "q_only_cot"]
    records = load_jsonl_records(args.output) if args.resume else []
    completed_ids = {record.get("id") for record in records} if args.resume else set()

    print(f"[{now_iso()}] loaded samples={len(samples)} existing_records={len(records)} endpoint={args.url} model={args.model_name}", flush=True)
    for sample_idx, item in enumerate(samples, 1):
        item_id = item.get("id")
        if item_id in completed_ids:
            continue
        item_record = {
            "time": now_iso(),
            "id": item_id,
            "predicted_label": item.get("predicted_label"),
            "knowledge_type": item.get("knowledge_type"),
            "m_fp_count": len(item.get("m_fp") or []),
            "results": {},
        }
        for mode in modes:
            result = run_mode(args, item, mode)
            item_record["results"][mode] = result
            time.sleep(args.delay)
        append_jsonl(args.output, item_record)
        records.append(item_record)
        status = {mode: item_record["results"][mode]["answer"] for mode in modes}
        correctness = {mode: item_record["results"][mode]["is_correct"] for mode in modes}
        print(f"[{now_iso()}] {sample_idx}/{len(samples)} id={item_id} answers={status} correct={correctness}", flush=True)
        if len(records) % 25 == 0:
            write_json(args.summary, build_summary(args, records, modes))
        time.sleep(args.delay)

    summary = build_summary(args, records, modes)
    write_json(args.summary, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
