"""Compare language models on the same messages: F1, latency and cost per 1000 messages.

Messages: the first N of each label group in the English dataset (--limit) plus the
multilingual set (dataset_multilingual.json, with conversation history). The small-talk
router and the result cache are switched off, so every message reaches the model.

Models are given as provider:model, for example
    python benchmark_models.py --models ollama:qwen3.5:4b ollama:llama3.2:3b
Cloud models cost money and only run with --allow-paid:
    python benchmark_models.py --allow-paid --models openrouter:meta-llama/llama-3.3-70b-instruct
Gemini (Google AI Studio key in GEMINI_API_KEY) runs on its free tier, slowed down to
stay under the per-minute limit:
    python benchmark_models.py --models gemini:gemini-3.1-flash-lite

Local models cost nothing per message (electricity is not counted). Latency of a
local model depends on this computer's GPU.
"""
import argparse
import json
import statistics
import time

from sklearn.metrics import f1_score

import requests

import llm_processor
from context_window import ContextWindowBuilder
from evaluate_llm import select_records
from llm_processor import LLMProcessor
from preprocessing import MessagePreprocessor

DATASET_PATH = "dataset_200_with answers.json"
MULTILINGUAL_PATH = "dataset_multilingual.json"
OUTPUT_PATH = "benchmark_results.json"
PAID_PROVIDERS = {"openrouter", "groq", "fireworks"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=["ollama:qwen3.5:4b"], help="provider:model, e.g. ollama:qwen3.5:4b")
    parser.add_argument("--limit", type=int, default=10, help="English messages per label group (default 10)")
    parser.add_argument("--allow-paid", action="store_true", help="allow cloud providers that charge per call")
    parser.add_argument("--output", default=OUTPUT_PATH)
    parser.add_argument("--min-interval", type=float, default=None,
                        help="seconds between calls to a cloud model (default: 4.5 for gemini, 0 otherwise)")
    return parser.parse_args()


def load_cases(limit):
    with open(DATASET_PATH, encoding="utf-8") as f:
        english = [dict(r, history=[], set="english") for r in select_records(json.load(f), limit)]
    with open(MULTILINGUAL_PATH, encoding="utf-8") as f:
        multilingual = [dict(r, set="multilingual") for r in json.load(f)]
    return english + multilingual


def make_processor(provider, model):
    processor = LLMProcessor()
    processor._providers = [provider]
    if provider == "ollama":
        processor._ollama_model = model
    elif provider == "openrouter":
        processor._openrouter_model = model
    elif provider == "fireworks":
        processor._fireworks_model = model
    elif provider == "gemini":
        processor._gemini_model = model
    elif provider == "groq":
        llm_processor.MODEL_NAME = model
    return processor


def run_model(spec, cases, preprocessor, min_interval=None):
    provider, model = spec.split(":", 1)
    processor = make_processor(provider, model)
    if min_interval is None:
        min_interval = 4.5 if provider == "gemini" else 0.0  # free tier: about 15 requests a minute
    if provider == "ollama":
        processor.analyze([{"sender": "User A", "message": "warm up"}])  # load the model first

    rows = []
    for i, case in enumerate(cases, start=1):
        builder = ContextWindowBuilder()
        for entry in case["history"]:
            builder.add_message(entry["sender"], entry["message"])
        processor.reset()
        processor.last_cost = None
        context = builder.build_context(preprocessor.process(case["message"]), "User A")

        if min_interval and rows:
            time.sleep(min_interval)
        start = time.time()
        result = processor.analyze(context)
        seconds = time.time() - start
        if getattr(processor, "last_error", None) == "rate limit":
            print("  rate limit reached, waiting a minute", flush=True)
            time.sleep(60)
            start = time.time()
            result = processor.analyze(context)
            seconds = time.time() - start
            if getattr(processor, "last_error", None) == "rate limit":
                print("  still limited (the daily quota is probably used up): stopping this model", flush=True)
                break
        # "router": the message had no text left after preprocessing (e.g. only "👍").
        answered = processor.last_provider in (provider, "router")
        rows.append({
            "message": case["message"], "set": case["set"], "answered": answered, "seconds": seconds,
            "cost": processor.last_cost or 0.0,
            "expected": [case["has_question"], case["has_complex_content"]],
            "predicted": [bool(result.get("has_question")), bool(result.get("has_complex_content"))],
            "question_answer": result.get("question_answer", ""),
            "complex_content_answer": result.get("complex_content_answer", ""),
        })
        mark = "ok " if rows[-1]["expected"] == rows[-1]["predicted"] else ("ERR" if not answered else "BAD")
        print(f"  [{i}/{len(cases)}] {mark} {seconds:5.1f}s {case['message'][:60]}", flush=True)
    return summarize(spec, rows), rows


def unload_ollama(model):
    """Free the GPU and RAM before the next model is loaded."""
    try:
        url = llm_processor._ollama_base_url() + "/api/generate"
        requests.post(url, json={"model": model, "keep_alive": 0}, timeout=30)
    except requests.RequestException:
        pass


def f1(rows, index):
    return f1_score([r["expected"][index] for r in rows], [r["predicted"][index] for r in rows], zero_division=0)


def summarize(spec, rows):
    if not rows:
        return {"model": spec, "messages": 0, "failed": 0, "f1_question": 0, "f1_complex": 0,
                "median_seconds": 0, "p90_seconds": 0, "usd_per_1000": 0}
    times = sorted(r["seconds"] for r in rows)
    summary = {
        "model": spec,
        "messages": len(rows),
        "failed": sum(not r["answered"] for r in rows),
        "f1_question": f1(rows, 0),
        "f1_complex": f1(rows, 1),
        "median_seconds": statistics.median(times),
        "p90_seconds": times[int(0.9 * (len(times) - 1))],
        "usd_per_1000": 1000 * sum(r["cost"] for r in rows) / len(rows),
    }
    for name in ("english", "multilingual"):
        part = [r for r in rows if r["set"] == name]
        if part:
            summary[f"f1_question_{name}"] = f1(part, 0)
            summary[f"f1_complex_{name}"] = f1(part, 1)
    return summary


def print_table(summaries):
    print(f"\n{'model':<40}{'F1 q':>6}{'F1 c':>6}{'F1 q ml':>9}{'F1 c ml':>9}{'failed':>8}{'median s':>10}{'p90 s':>7}{'$/1000':>8}")
    for s in summaries:
        print(f"{s['model']:<40}{s['f1_question']:>6.2f}{s['f1_complex']:>6.2f}"
              f"{s.get('f1_question_multilingual', 0):>9.2f}{s.get('f1_complex_multilingual', 0):>9.2f}"
              f"{s['failed']:>8}{s['median_seconds']:>10.1f}{s['p90_seconds']:>7.1f}{s['usd_per_1000']:>8.2f}")
    print("F1 q / F1 c: all messages; 'ml': multilingual set only (English, Russian, Latvian).")


def main():
    args = parse_args()
    paid = [m for m in args.models if m.split(":", 1)[0] in PAID_PROVIDERS]
    if paid and not args.allow_paid:
        raise SystemExit(f"These models cost money per call: {', '.join(paid)}. Add --allow-paid to run them.")

    # Measure the model itself: no small-talk router, no result cache.
    llm_processor.ROUTER_ENABLED = False
    llm_processor.RESULT_CACHE_ENABLED = False

    cases = load_cases(args.limit)
    preprocessor = MessagePreprocessor()
    summaries, details = [], {}
    for spec in args.models:
        print(f"\n### {spec} ({len(cases)} messages)")
        summary, rows = run_model(spec, cases, preprocessor, args.min_interval)
        summaries.append(summary)
        details[spec] = rows
        if spec.startswith("ollama:"):
            unload_ollama(spec.split(":", 1)[1])

    print_table(summaries)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"summaries": summaries, "details": details}, f, ensure_ascii=False, indent=2)
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
