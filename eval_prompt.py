"""Prompt regression check: run the local model on a fixed set and compare F1 with a baseline.

    python eval_prompt.py                     # check, exit code 1 if F1 dropped
    python eval_prompt.py --update-baseline   # accept the current scores as the new baseline

The set (eval/ci_set.json, 39 messages in English, Russian and Latvian, some with history)
and the baseline (eval/ci_baseline.json) are in Git. CI runs this on every pull request
that changes the prompt or the analysis code (.github/workflows/prompt-regression.yml).

The small-talk router and the result cache are off: the check measures the prompt itself.
Answers are repeatable on one machine (fixed seed), but may differ slightly between a
GPU and a CPU. If the first CI run fails without a real change, record the baseline on
the CI machine itself: run the workflow by hand with "update baseline" checked and copy
the printed baseline into eval/ci_baseline.json.
"""
import argparse
import json
import os
import sys
import time

from sklearn.metrics import f1_score

import llm_processor
from context_window import ContextWindowBuilder
from llm_processor import LLMProcessor
from preprocessing import MessagePreprocessor

SET_PATH = os.path.join("eval", "ci_set.json")
BASELINE_PATH = os.path.join("eval", "ci_baseline.json")
# Below one wrong decision (about 0.03 F1 on 39 messages): any new mistake fails the check.
DEFAULT_TOLERANCE = 0.02
MAX_FAILED = 2  # answers that were not valid JSON or did not arrive


def parse_args():
    parser = argparse.ArgumentParser(description="Prompt regression check")
    parser.add_argument("--update-baseline", action="store_true", help="save the current scores as the baseline")
    parser.add_argument("--report", help="also write the results to this JSON file")
    return parser.parse_args()


def run(cases):
    llm_processor.ROUTER_ENABLED = False
    llm_processor.RESULT_CACHE_ENABLED = False
    processor = LLMProcessor()
    processor._providers = ["ollama"]
    preprocessor = MessagePreprocessor()

    print("Loading the model…", flush=True)
    processor.analyze([{"sender": "User A", "message": "warm up"}])

    rows = []
    for i, case in enumerate(cases, start=1):
        builder = ContextWindowBuilder()
        for entry in case["history"]:
            builder.add_message(entry["sender"], entry["message"])
        processor.reset()
        context = builder.build_context(preprocessor.process(case["message"]), "User A")
        start = time.time()
        result = processor.analyze(context)
        row = {
            "id": case["id"],
            "message": case["message"],
            "seconds": round(time.time() - start, 1),
            # "router": nothing left after preprocessing (e.g. only an emoji), handled without the model.
            "answered": processor.last_provider in ("ollama", "router"),
            "expected": [case["has_question"], case["has_complex_content"]],
            "predicted": [bool(result.get("has_question")), bool(result.get("has_complex_content"))],
            "question_answer": result.get("question_answer", ""),
            "complex_content_answer": result.get("complex_content_answer", ""),
        }
        rows.append(row)
        mark = "ok " if row["expected"] == row["predicted"] else "MISS"
        if not row["answered"]:
            mark = "FAIL"
        print(f"[{i}/{len(cases)}] {mark} {row['seconds']:5.1f}s {case['message'][:60]}", flush=True)
    return rows


def scores(rows):
    def f1(index):
        return round(f1_score([r["expected"][index] for r in rows], [r["predicted"][index] for r in rows],
                              zero_division=0), 3)
    return {"f1_question": f1(0), "f1_complex": f1(1), "failed": sum(not r["answered"] for r in rows)}


def check(current, baseline):
    """Returns a list of problems; empty means the check passed."""
    tolerance = baseline.get("tolerance", DEFAULT_TOLERANCE)
    problems = []
    for key, name in (("f1_question", "F1 for questions"), ("f1_complex", "F1 for complex terms")):
        if current[key] < baseline[key] - tolerance:
            problems.append(f"{name} dropped from {baseline[key]:.3f} to {current[key]:.3f} "
                            f"(allowed: down to {baseline[key] - tolerance:.3f}).")
    if current["failed"] > MAX_FAILED:
        problems.append(f"{current['failed']} answers failed (allowed: {MAX_FAILED}).")
    return problems


def markdown_report(current, baseline, problems, rows):
    lines = ["## Prompt regression", ""]
    lines.append("| | Baseline | This change |")
    lines.append("|---|:---:|:---:|")
    lines.append(f"| F1 questions | {baseline.get('f1_question', '–')} | {current['f1_question']} |")
    lines.append(f"| F1 complex terms | {baseline.get('f1_complex', '–')} | {current['f1_complex']} |")
    lines.append(f"| Failed answers | {baseline.get('failed', '–')} | {current['failed']} |")
    lines.append("")
    lines.append("**Failed:** " + " ".join(problems) if problems else "**Passed.**")
    misses = [r for r in rows if r["expected"] != r["predicted"] or not r["answered"]]
    if misses:
        lines += ["", "Wrong decisions (expected → predicted, as [question, complex term]):", ""]
        for r in misses:
            lines.append(f"- `{r['id']}` {r['message']} : {r['expected']} → {r['predicted']}")
    return "\n".join(lines) + "\n"


def main():
    args = parse_args()
    with open(SET_PATH, encoding="utf-8") as f:
        cases = json.load(f)
    rows = run(cases)
    current = scores(rows)

    if args.report:
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump({"scores": current, "rows": rows}, f, ensure_ascii=False, indent=2)

    if args.update_baseline:
        baseline = dict(current, tolerance=DEFAULT_TOLERANCE, model=llm_processor.OLLAMA_MODEL)
        with open(BASELINE_PATH, "w", encoding="utf-8", newline="\n") as f:
            json.dump(baseline, f, indent=2)
            f.write("\n")
        print(f"\nBaseline saved to {BASELINE_PATH}: {current}")
        summary_path = os.getenv("GITHUB_STEP_SUMMARY")
        if summary_path:
            with open(summary_path, "a", encoding="utf-8") as f:
                f.write("## New baseline\n\nCopy this into `eval/ci_baseline.json`:\n\n```json\n"
                        + json.dumps(baseline, indent=2) + "\n```\n")
        return 0

    with open(BASELINE_PATH, encoding="utf-8") as f:
        baseline = json.load(f)
    problems = check(current, baseline)
    report = markdown_report(current, baseline, problems, rows)
    print("\n" + report)
    summary_path = os.getenv("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write(report)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
