#!/usr/bin/env python3
import argparse
import copy
import json
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from test_openai_compatible_three_modes import (  # noqa: E402
    DEFAULT_INPUT,
    DEFAULT_URL,
    append_jsonl,
    build_summary,
    load_jsonl_records,
    now_iso,
    run_mode,
    write_json,
)

MODES = ["q_only_direct", "q_mfp_direct", "q_only_cot"]
ERROR_ANSWERS = {"REQUEST_ERROR", "PARSE_ERROR"}


def load_retry_records(path):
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


def collect_error_pairs(original_records):
    pairs = []
    for record in original_records:
        for mode in MODES:
            result = record["results"][mode]
            if result.get("answer") in ERROR_ANSWERS:
                pairs.append((record["id"], mode, result.get("answer")))
    return pairs


def build_merged_records(original_records, retry_records):
    merged = [copy.deepcopy(record) for record in original_records]
    index = {record["id"]: record for record in merged}
    for retry in retry_records:
        item_id = retry["id"]
        mode = retry["mode"]
        if item_id not in index:
            continue
        replacement = copy.deepcopy(retry["result"])
        replacement["retried_from"] = retry.get("original_answer")
        replacement["retry_time"] = retry.get("time")
        index[item_id]["results"][mode] = replacement
    return merged


def main():
    parser = argparse.ArgumentParser(description="Retry only REQUEST_ERROR/PARSE_ERROR modes from an OpenAI-compatible three-mode run.")
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--original", required=True)
    parser.add_argument("--retry-output", required=True)
    parser.add_argument("--merged-output", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--model-name", default="gpt-5.2")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--direct-max-tokens", type=int, default=16)
    parser.add_argument("--cot-max-tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--delay", type=float, default=0.1)
    parser.add_argument("--summary-every", type=int, default=25)
    parser.add_argument("--reasoning-effort", default="none")
    parser.add_argument("--reasoning-summary", default=None)
    parser.add_argument("--retry-without-reasoning", action="store_true")
    args = parser.parse_args()

    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    samples_by_id = {item.get("id"): item for item in data}
    original_records = load_jsonl_records(args.original)
    retry_records = load_retry_records(args.retry_output)
    completed_pairs = {(record.get("id"), record.get("mode")) for record in retry_records}
    error_pairs = collect_error_pairs(original_records)
    pending_pairs = [(item_id, mode, original_answer) for item_id, mode, original_answer in error_pairs if (item_id, mode) not in completed_pairs]

    print(
        f"[{now_iso()}] original_records={len(original_records)} error_pairs={len(error_pairs)} "
        f"existing_retries={len(retry_records)} pending_retries={len(pending_pairs)} endpoint={args.url} model={args.model_name}",
        flush=True,
    )

    for idx, (item_id, mode, original_answer) in enumerate(pending_pairs, 1):
        item = samples_by_id.get(item_id)
        if item is None:
            result = {
                "answer": "REQUEST_ERROR",
                "raw_answer": "",
                "is_correct": False,
                "elapsed": None,
                "request_error": f"missing sample id={item_id}",
            }
        else:
            result = run_mode(args, item, mode)

        retry_record = {
            "time": now_iso(),
            "id": item_id,
            "mode": mode,
            "predicted_label": item.get("predicted_label") if item else None,
            "knowledge_type": item.get("knowledge_type") if item else None,
            "original_answer": original_answer,
            "result": result,
        }
        append_jsonl(args.retry_output, retry_record)
        retry_records.append(retry_record)
        print(
            f"[{now_iso()}] retry {idx}/{len(pending_pairs)} id={item_id} mode={mode} "
            f"from={original_answer} to={result.get('answer')} correct={result.get('is_correct')}",
            flush=True,
        )

        if len(retry_records) % args.summary_every == 0:
            merged_records = build_merged_records(original_records, retry_records)
            write_json(args.summary, build_summary(args, merged_records, MODES))
        time.sleep(args.delay)

    merged_records = build_merged_records(original_records, retry_records)
    Path(args.merged_output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.merged_output).open("w", encoding="utf-8") as f:
        for record in merged_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = build_summary(args, merged_records, MODES)
    summary["retry"] = {
        "original": args.original,
        "retry_output": args.retry_output,
        "merged_output": args.merged_output,
        "error_pairs": len(error_pairs),
        "retry_records": len(retry_records),
        "remaining_error_pairs": sum(
            1
            for record in merged_records
            for mode in MODES
            if record["results"][mode].get("answer") in ERROR_ANSWERS
        ),
    }
    write_json(args.summary, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
