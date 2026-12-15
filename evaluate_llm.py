import argparse
import json
import time

from llm_processor import LLMProcessor
from preprocessing import MessagePreprocessor


DATASET_PATH = "dataset_200_with answers.json"
OUTPUT_PATH = "llm_results.json"
# Pause between requests to cloud providers (rate limits). The local model needs none.
SLEEP_BETWEEN_CLOUD_REQUESTS = 1.5


def build_annotation(llm_result: dict) -> str:
    has_q = llm_result.get("has_question", False)
    has_c = llm_result.get("has_complex_content", False)
    q_ans = llm_result.get("question_answer", "")
    c_ans = llm_result.get("complex_content_answer", "")

    if has_q and has_c:
        return q_ans + "\n" + c_ans
    if has_q:
        return q_ans
    if has_c:
        return c_ans
    return ""


def parse_args():
    parser = argparse.ArgumentParser(description="Run the LLM over the labeled dataset.")
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Only the first N messages of each label group (the local model takes ~11 s per message).",
    )
    parser.add_argument("--output", default=OUTPUT_PATH, help=f"Where to save results (default: {OUTPUT_PATH}).")
    return parser.parse_args()


def select_records(dataset: list, limit) -> list:
    """Keep the first `limit` records of each (has_question, has_complex_content) group."""
    if limit is None:
        return dataset
    taken = {}
    selected = []
    for record in dataset:
        group = (record["has_question"], record["has_complex_content"])
        if taken.get(group, 0) < limit:
            taken[group] = taken.get(group, 0) + 1
            selected.append(record)
    return selected


def main():
    args = parse_args()
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = select_records(json.load(f), args.limit)

    preprocessor = MessagePreprocessor()
    processor = LLMProcessor()

    results = []
    successful = 0  # records where LLM detected at least one flag (question or complex)

    for i, record in enumerate(dataset, start=1):
        message = record["message"]
        print(f"Processing {i}/{len(dataset)}: {message}")

        preprocessed = preprocessor.process(message)
        context = [{"sender": "current", "message": preprocessed}]

        llm_output = processor.analyze(context)

        predicted_has_question = llm_output.get("has_question", False)
        predicted_has_complex = llm_output.get("has_complex_content", False)
        predicted_answer = build_annotation(llm_output)

        if predicted_has_question or predicted_has_complex:
            successful += 1

        results.append({
            "id": record["id"],
            "message": message,
            "expected_has_question": record["has_question"],
            "expected_has_complex_content": record["has_complex_content"],
            "expected_answer": record.get("expected_answer", ""),
            "predicted_has_question": predicted_has_question,
            "predicted_has_complex_content": predicted_has_complex,
            "predicted_answer": predicted_answer,
        })

        if processor.last_provider is None:
            print("  WARNING: no provider answered; this record counts as 'nothing detected'")
        elif processor.last_provider != "ollama" and i < len(dataset):
            time.sleep(SLEEP_BETWEEN_CLOUD_REQUESTS)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\nDone. Records with at least one flag detected: {successful}/{len(dataset)}")
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
