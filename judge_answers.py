"""LLM-as-judge: check the notes a model wrote, not only whether it decided to write one.

F1 only measures the decision "is there a question / a complex term". This script asks a
judge model whether each note is right:
    correct      the facts are true (a wrong definition fails here)
    on_point     a question note answers or describes the actual question; a term note
                 explains the term that is in the message
    language     the note is in the language of the message
    clear        1-3 plain sentences, no unexplained jargon, no "as I said before"

Input: a results file from benchmark_models.py or eval_prompt.py --report.

    python judge_answers.py benchmark_results.json --model ollama:qwen3.5:4b --limit 40
    python judge_answers.py benchmark_results.json --judge openrouter:<model> --allow-paid

A local judge costs nothing but is weak, and judging its own answers it tends to approve
them. Check the judge before trusting it: label --check-sample notes yourself in the
written file (field "human_ok") and run with --agreement to see how often you agree.
"""
import argparse
import json
import random
import time

import llm_processor
from llm_processor import LLMProcessor

PAID_PROVIDERS = {"openrouter", "groq", "fireworks"}
CRITERIA = ("correct", "on_point", "language", "clear")

JUDGE_PROMPT = """You check notes written by a reading assistant in a chat messenger.
The assistant reads a chat message and writes a short note for the person receiving it:
- a "question" note answers the question in the message, or, if only the people in the chat
  can know the answer, says in one sentence what the sender wants to know;
- a "term" note explains a complex term that appears in the message.

You get the chat history, the message and one note. Answer four checks with true or false:
- correct: every fact in the note is true. A definition that is wrong or confuses two things is false.
  If the note only describes what the sender wants to know, it is correct if that description is right.
- on_point: a question note deals with the actual question (using the history if needed);
  a term note explains a term that is written in the message, not a different one.
- language: the note is written in the same language as the message.
- clear: 1-3 plain sentences that a non-expert understands, with no new unexplained jargon.

Be strict: if you are not sure a fact is true, correct is false.
Reply with JSON only: {"correct": bool, "on_point": bool, "language": bool, "clear": bool, "reason": "one short sentence"}"""


def parse_args():
    parser = argparse.ArgumentParser(description="Judge the notes in a results file")
    parser.add_argument("results", help="benchmark_results.json or an eval_prompt.py --report file")
    parser.add_argument("--model", help="which model's notes to judge (a key in the results file)")
    parser.add_argument("--judge", default="ollama:qwen3.5:4b", help="judge model as provider:model")
    parser.add_argument("--allow-paid", action="store_true", help="allow a cloud judge that charges per call")
    parser.add_argument("--limit", type=int, help="judge only the first N notes")
    parser.add_argument("--output", default="judge_results.json")
    parser.add_argument("--check-sample", type=int, default=30, help="notes marked for a human check")
    parser.add_argument("--agreement", action="store_true",
                        help="only compare the judge with the human_ok labels in --output")
    return parser.parse_args()


def load_rows(path, model):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if "details" in data:  # benchmark_models.py
        models = list(data["details"])
        name = model or models[0]
        if name not in data["details"]:
            raise SystemExit(f"No results for {name}; the file has: {', '.join(models)}")
        return name, data["details"][name]
    return model or "eval_prompt", data["rows"]  # eval_prompt.py --report


def notes_from(rows, history_by_message):
    notes = []
    for row in rows:
        for kind, field in (("question", "question_answer"), ("term", "complex_content_answer")):
            text = (row.get(field) or "").strip()
            if text:
                notes.append({
                    "message": row["message"],
                    "history": row.get("history") or history_by_message.get(row["message"], []),
                    "kind": kind,
                    "note": text,
                })
    return notes


def history_index():
    """History of the multilingual messages, which results files do not store."""
    index = {}
    for path in ("dataset_multilingual.json", "eval/ci_set.json"):
        try:
            with open(path, encoding="utf-8") as f:
                for case in json.load(f):
                    index.setdefault(case["message"], case.get("history", []))
        except FileNotFoundError:
            pass
    return index


def judge_prompt(note):
    history = "\n".join(f"{h['sender']}: {h['message']}" for h in note["history"]) or "(none)"
    return (f"<history>\n{history}\n</history>\n<message>\n{note['message']}\n</message>\n"
            f"<note kind=\"{note['kind']}\">\n{note['note']}\n</note>")


def make_judge(spec):
    """Returns a function (system_prompt, user_prompt) -> raw reply text or None."""
    provider, model = spec.split(":", 1)
    processor = LLMProcessor()
    if provider == "ollama":
        processor._ollama_model = model
    elif provider == "openrouter":
        processor._openrouter_model = model
    else:
        raise SystemExit(f"Unsupported judge provider: {provider}")
    url = llm_processor.OPENROUTER_URL

    def call(system_prompt, user_prompt):
        import requests
        try:
            if provider == "ollama":
                body = processor._ollama_body(system_prompt, user_prompt, stream=False)
                response = requests.post(processor._ollama_url, json=body, timeout=180)
                response.raise_for_status()
                return response.json()["message"]["content"]
            response = requests.post(url, headers={"Authorization": f"Bearer {llm_processor.OPENROUTER_API_KEY}"},
                                     json={"model": model, "temperature": 0,
                                           "messages": [{"role": "system", "content": system_prompt},
                                                        {"role": "user", "content": user_prompt}]},
                                     timeout=60)
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
        except Exception:
            return None

    return call


def parse_verdict(raw):
    if raw is None:
        return None
    try:
        data = json.loads(llm_processor._strip_code_fence(raw))
    except ValueError:
        return None
    if not isinstance(data, dict) or not all(isinstance(data.get(c), bool) for c in CRITERIA):
        return None
    return {c: data[c] for c in CRITERIA} | {"reason": str(data.get("reason", ""))}


def summarize(judged):
    valid = [j for j in judged if j["verdict"]]
    summary = {"notes": len(judged), "judged": len(valid)}
    if valid:
        for c in CRITERIA:
            summary[c] = round(sum(j["verdict"][c] for j in valid) / len(valid), 3)
        summary["all_ok"] = round(sum(all(j["verdict"][c] for c in CRITERIA) for j in valid) / len(valid), 3)
    return summary


def agreement(judged):
    checked = [j for j in judged if isinstance(j.get("human_ok"), bool) and j["verdict"]]
    if not checked:
        return None
    same = sum(all(j["verdict"][c] for c in CRITERIA) == j["human_ok"] for j in checked)
    return {"checked": len(checked), "agree": round(same / len(checked), 3)}


def main():
    args = parse_args()
    if args.agreement:
        with open(args.output, encoding="utf-8") as f:
            result = agreement(json.load(f)["notes"])
        print(result or "No notes with a human_ok label yet.")
        return

    if args.judge.split(":", 1)[0] in PAID_PROVIDERS and not args.allow_paid:
        raise SystemExit(f"The judge {args.judge} costs money per call. Add --allow-paid to use it.")

    name, rows = load_rows(args.results, args.model)
    notes = notes_from(rows, history_index())[:args.limit]
    call = make_judge(args.judge)
    print(f"Judging {len(notes)} notes by {name} with {args.judge}")

    judged = []
    for i, note in enumerate(notes, start=1):
        start = time.time()
        verdict = parse_verdict(call(JUDGE_PROMPT, judge_prompt(note)))
        judged.append(dict(note, verdict=verdict))
        mark = "??" if verdict is None else ("ok" if all(verdict[c] for c in CRITERIA) else "NO")
        print(f"[{i}/{len(notes)}] {mark} {time.time() - start:4.1f}s {note['kind']:<8} {note['message'][:50]}",
              flush=True)

    # A fixed random sample for a person to check: set "human_ok" to true or false.
    for index in random.Random(1).sample(range(len(judged)), min(args.check_sample, len(judged))):
        judged[index]["human_ok"] = None

    summary = summarize(judged)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"model": name, "judge": args.judge, "summary": summary, "notes": judged},
                  f, ensure_ascii=False, indent=2)
    print(f"\n{summary}\nSaved to {args.output}. Notes with \"human_ok\": null are the ones to check by hand.")


if __name__ == "__main__":
    main()
