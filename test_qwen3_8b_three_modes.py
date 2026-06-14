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
DEFAULT_OUTPUT = "/data/shengkang/.virtualenvs/factual_premise/logs/qwen3_8b_three_mode_100_20260523.jsonl"
DEFAULT_SUMMARY = "/data/shengkang/.virtualenvs/factual_premise/logs/qwen3_8b_three_mode_100_20260523_summary.json"
DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen3-8b"

SYSTEM_DIRECT = "你是一个严格的选择题回答器。禁止输出推理过程。禁止搜索。只能输出一个大写选项字母。"
SYSTEM_COT = "你是一个选择题解题器。可以在回答中给出简短逐步分析，但禁止联网搜索，API 思考模式关闭。最后必须给出一个明确选项字母。"

PROMPT_Q_ONLY_DIRECT = """请回答下面的选择题。

规则：
1. 不要输出推理过程；
2. 不要输出解释；
3. 不要使用搜索；
4. 只输出一个大写选项字母，例如 A、B、C 或 D。

Question:
{Q}

只输出一个选项字母："""

PROMPT_Q_MFP_DIRECT = """请只依据 Question 和 Factual Premises 回答下面的选择题。

规则：
1. 只能使用 Factual Premises 中的事实和 Question 中给出的信息；
2. 不要使用外部知识；
3. 不要输出推理过程；
4. 不要输出解释；
5. 不要使用搜索；
6. 只输出一个大写选项字母，例如 A、B、C 或 D。

Question:
{Q}

Factual Premises:
{m_fp}

只输出一个选项字母："""

PROMPT_Q_ONLY_COT = """请回答下面的选择题。

规则：
1. 不要使用搜索；
2. 可以用简短逐步分析来解题；
3. 最后一行必须写成：答案：X，其中 X 是一个大写选项字母。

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


def parse_answer(text):
    cleaned = unicodedata.normalize("NFKC", text).strip().upper()
    final_matches = re.findall(r"答案\s*[:：]\s*([A-Z])", cleaned)
    if final_matches:
        return final_matches[-1]
    cleaned_stripped = cleaned.strip('"\'` \t\r\n。；;,.，：:')
    if re.fullmatch(r"[A-Z]", cleaned_stripped):
        return cleaned_stripped
    option_matches = re.findall(r"(?<![A-Z])([A-Z])(?![A-Z])", cleaned)
    if option_matches:
        return option_matches[-1]
    raise ValueError(f"Cannot parse answer option from output: {text[:200]}")


def call_chat(args, api_key, system_prompt, user_prompt, max_tokens):
    payload = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": max_tokens,
        "enable_thinking": False,
        "enable_search": False,
    }
    url = args.base_url.rstrip("/") + "/chat/completions"
    response = requests.post(
        url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=args.timeout,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"HTTP {response.status_code}: {response.text[:1000]}")
    return response.json()


def run_mode(args, api_key, item, mode):
    if mode == "q_only_direct":
        system_prompt = SYSTEM_DIRECT
        user_prompt = PROMPT_Q_ONLY_DIRECT.format(Q=item.get("Q", ""))
        max_tokens = args.direct_max_tokens
    elif mode == "q_mfp_direct":
        system_prompt = SYSTEM_DIRECT
        user_prompt = PROMPT_Q_MFP_DIRECT.format(
            Q=item.get("Q", ""),
            m_fp=json.dumps(item.get("m_fp") or [], ensure_ascii=False, indent=2),
        )
        max_tokens = args.direct_max_tokens
    elif mode == "q_only_cot":
        system_prompt = SYSTEM_COT
        user_prompt = PROMPT_Q_ONLY_COT.format(Q=item.get("Q", ""))
        max_tokens = args.cot_max_tokens
    else:
        raise ValueError(f"unknown mode: {mode}")

    started = time.time()
    response_json = call_chat(args, api_key, system_prompt, user_prompt, max_tokens)
    elapsed = round(time.time() - started, 3)
    raw = extract_content(response_json)
    answer = parse_answer(raw)
    correct = answer == str(item.get("predicted_label", "")).strip().upper()
    return {
        "answer": answer,
        "raw_answer": raw,
        "is_correct": correct,
        "elapsed": elapsed,
    }


def main():
    parser = argparse.ArgumentParser(description="Run Qwen3-8B three-mode answer tests on minimal_fp samples.")
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--summary", default=DEFAULT_SUMMARY)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--api-key-env", default="DASHSCOPE_API_KEY")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--direct-max-tokens", type=int, default=8)
    parser.add_argument("--cot-max-tokens", type=int, default=512)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--delay", type=float, default=0.1)
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise SystemExit(f"Missing API key env var: {args.api_key_env}")

    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    samples = data[args.start: args.start + args.limit]
    modes = ["q_only_direct", "q_mfp_direct", "q_only_cot"]
    records = []

    print(f"[{now_iso()}] loaded samples={len(samples)} model={args.model}", flush=True)
    for sample_idx, item in enumerate(samples, 1):
        item_record = {
            "time": now_iso(),
            "id": item.get("id"),
            "predicted_label": item.get("predicted_label"),
            "m_fp_count": len(item.get("m_fp") or []),
            "results": {},
        }
        for mode in modes:
            result = run_mode(args, api_key, item, mode)
            item_record["results"][mode] = result
            time.sleep(args.delay)
        append_jsonl(args.output, item_record)
        records.append(item_record)
        status = {mode: item_record["results"][mode]["answer"] for mode in modes}
        correctness = {mode: item_record["results"][mode]["is_correct"] for mode in modes}
        print(f"[{now_iso()}] {sample_idx}/{len(samples)} id={item.get('id')} answers={status} correct={correctness}", flush=True)
        time.sleep(args.delay)

    by_mode = {}
    for mode in modes:
        correct = sum(1 for r in records if r["results"][mode]["is_correct"])
        by_mode[mode] = {
            "correct": correct,
            "total": len(records),
            "accuracy": round(correct / len(records), 4) if records else 0,
            "answer_distribution": dict(Counter(r["results"][mode]["answer"] for r in records)),
        }

    pattern_counts = Counter()
    ids_by_pattern = defaultdict(list)
    for r in records:
        pattern = tuple(mode for mode in modes if r["results"][mode]["is_correct"])
        pattern_key = "+".join(pattern) if pattern else "none_correct"
        pattern_counts[pattern_key] += 1
        ids_by_pattern[pattern_key].append(r["id"])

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

    summary = {
        "time": now_iso(),
        "model": args.model,
        "total": len(records),
        "api_options": {
            "enable_thinking": False,
            "enable_search": False,
            "temperature": args.temperature,
            "top_p": args.top_p,
        },
        "modes": {
            "q_only_direct": "Only Q, direct answer, no chain-of-thought prompt.",
            "q_mfp_direct": "Q plus m_fp, direct answer, instructed to use only m_fp and Q.",
            "q_only_cot": "Only Q, prompt asks for brief step-by-step analysis; API thinking/search disabled.",
        },
        "by_mode": by_mode,
        "correctness_pattern_counts": dict(pattern_counts),
        "ids_by_pattern": dict(ids_by_pattern),
        "pair_agreement": pair_agreement,
    }
    write_json(args.summary, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
