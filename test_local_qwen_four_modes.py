#!/usr/bin/env python3
import argparse
import json
import re
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import requests

DEFAULT_INPUT = "/data/shengkang/.virtualenvs/factual_premise/benchmark/minimal_fp.json"
DEFAULT_OUTPUT = "/data/shengkang/.virtualenvs/factual_premise/logs/qwen2_5_7b_four_mode_100_20260523.jsonl"
DEFAULT_SUMMARY = "/data/shengkang/.virtualenvs/factual_premise/logs/qwen2_5_7b_four_mode_100_20260523_summary.json"
DEFAULT_URL = "http://127.0.0.1:8001/generate"
DEFAULT_MODEL_NAME = "qwen2.5-7B-local"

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

PROMPT_Q_MFP_COT = """你是一个选择题解题器。请只依据 Question 和 Factual Premises 回答下面的选择题。

规则：
1. 只能使用 Factual Premises 中的事实和 Question 中给出的信息；
2. 不要使用外部知识；
3. 不要使用搜索；
4. 不要使用模型内置思考模式；
5. 可以在普通输出中给出简短逐步分析；
6. 最后一行必须写成：答案：X，其中 X 是一个大写选项字母。

Question:
{Q}

Factual Premises:
{m_fp}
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


def extract_generated_text(response):
    try:
        value = response.json()
    except ValueError:
        return response.text
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("generated_text", "text", "response", "output", "content", "answer"):
            if isinstance(value.get(key), str):
                return value[key]
        if isinstance(value.get("outputs"), list) and value["outputs"]:
            first = value["outputs"][0]
            if isinstance(first, str):
                return first
            if isinstance(first, dict):
                for key in ("text", "generated_text", "content", "output"):
                    if isinstance(first.get(key), str):
                        return first[key]
        if isinstance(value.get("choices"), list) and value["choices"]:
            first = value["choices"][0]
            if isinstance(first, dict):
                if isinstance(first.get("text"), str):
                    return first["text"]
                message = first.get("message")
                if isinstance(message, dict) and isinstance(message.get("content"), str):
                    return message["content"]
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


def call_generate(args, prompt, max_new_tokens):
    started = time.time()
    response = requests.post(
        args.url,
        headers={"Content-Type": "application/json"},
        json={
            "prompt": prompt,
            "max_new_tokens": max_new_tokens,
            "temperature": args.temperature,
        },
        timeout=args.timeout,
    )
    elapsed = round(time.time() - started, 3)
    if response.status_code >= 400:
        raise RuntimeError(f"HTTP {response.status_code}: {response.text[:1000]}")
    return strip_prompt_echo(extract_generated_text(response), prompt), elapsed


def run_mode(args, item, mode):
    if mode == "q_only_direct":
        prompt = PROMPT_Q_ONLY_DIRECT.format(Q=item.get("Q", ""))
        max_new_tokens = args.direct_max_tokens
    elif mode == "q_mfp_direct":
        prompt = PROMPT_Q_MFP_DIRECT.format(
            Q=item.get("Q", ""),
            m_fp=json.dumps(item.get("m_fp") or [], ensure_ascii=False, indent=2),
        )
        max_new_tokens = args.direct_max_tokens
    elif mode == "q_only_cot":
        prompt = PROMPT_Q_ONLY_COT.format(Q=item.get("Q", ""))
        max_new_tokens = args.cot_max_tokens
    elif mode == "q_mfp_cot":
        prompt = PROMPT_Q_MFP_COT.format(
            Q=item.get("Q", ""),
            m_fp=json.dumps(item.get("m_fp") or [], ensure_ascii=False, indent=2),
        )
        max_new_tokens = args.cot_max_tokens
    else:
        raise ValueError(f"unknown mode: {mode}")

    try:
        raw, elapsed = call_generate(args, prompt, max_new_tokens)
    except Exception as exc:
        return {
            "answer": "REQUEST_ERROR",
            "raw_answer": "",
            "is_correct": False,
            "elapsed": None,
            "request_error": repr(exc),
        }
    try:
        answer = parse_answer(raw)
        parse_error = None
    except ValueError as exc:
        answer = "PARSE_ERROR"
        parse_error = str(exc)
    result = {
        "answer": answer,
        "raw_answer": raw,
        "is_correct": answer == str(item.get("predicted_label", "")).strip().upper(),
        "elapsed": elapsed,
    }
    if parse_error:
        result["parse_error"] = parse_error
    return result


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
            "wrong_ids": [r["id"] for r in records if not r["results"][mode]["is_correct"]],
        }

    pattern_counts = Counter()
    ids_by_pattern = defaultdict(list)
    for r in records:
        pattern = tuple(mode for mode in modes if r["results"][mode]["is_correct"])
        key = "+".join(pattern) if pattern else "none_correct"
        pattern_counts[key] += 1
        ids_by_pattern[key].append(r["id"])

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

    kt = {}
    for mode in modes:
        correct_counter = Counter()
        wrong_counter = Counter()
        for r in records:
            key = r.get("knowledge_type") or "UNKNOWN"
            if r["results"][mode]["is_correct"]:
                correct_counter[key] += 1
            else:
                wrong_counter[key] += 1
        kt[mode] = {
            "correct": dict(correct_counter),
            "wrong": dict(wrong_counter),
        }

    return {
        "time": now_iso(),
        "model": args.model_name,
        "endpoint": args.url,
        "total": len(records),
        "request_options": {
            "temperature": args.temperature,
            "direct_max_tokens": args.direct_max_tokens,
            "cot_max_tokens": args.cot_max_tokens,
        },
        "modes": {
            "q_only_direct": "Only Q, direct answer.",
            "q_mfp_direct": "Q plus m_fp, direct answer.",
            "q_only_cot": "Only Q, chain-of-thought prompt.",
            "q_mfp_cot": "Q plus m_fp, chain-of-thought prompt.",
        },
        "by_mode": by_mode,
        "knowledge_type": kt,
        "correctness_pattern_counts": dict(pattern_counts),
        "ids_by_pattern": dict(ids_by_pattern),
        "pair_agreement": pair_agreement,
    }


def main():
    parser = argparse.ArgumentParser(description="Run local qwen2.5-7B four-mode tests.")
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--summary", default=DEFAULT_SUMMARY)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--direct-max-tokens", type=int, default=16)
    parser.add_argument("--cot-max-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--delay", type=float, default=0.05)
    args = parser.parse_args()

    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    samples = data[args.start: args.start + args.limit]
    modes = ["q_only_direct", "q_mfp_direct", "q_only_cot", "q_mfp_cot"]
    records = []

    print(f"[{now_iso()}] loaded samples={len(samples)} endpoint={args.url}", flush=True)
    for sample_idx, item in enumerate(samples, 1):
        item_record = {
            "time": now_iso(),
            "id": item.get("id"),
            "predicted_label": item.get("predicted_label"),
            "knowledge_type": item.get("knowledge_type"),
            "m_fp_count": len(item.get("m_fp") or []),
            "results": {},
        }
        for mode in modes:
            item_record["results"][mode] = run_mode(args, item, mode)
            time.sleep(args.delay)
        append_jsonl(args.output, item_record)
        records.append(item_record)
        status = {mode: item_record["results"][mode]["answer"] for mode in modes}
        correctness = {mode: item_record["results"][mode]["is_correct"] for mode in modes}
        print(f"[{now_iso()}] {sample_idx}/{len(samples)} id={item.get('id')} answers={status} correct={correctness}", flush=True)
        if len(records) % 10 == 0:
            write_json(args.summary, build_summary(args, records, modes))
        time.sleep(args.delay)

    summary = build_summary(args, records, modes)
    write_json(args.summary, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
