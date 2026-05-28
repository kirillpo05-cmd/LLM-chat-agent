import json
import time

from llm_processor import LLMProcessor
from preprocessing import MessagePreprocessor


DATASET_PATH = "dataset_200_with answers.json"
OUTPUT_PATH = "llm_results.json"
SLEEP_BETWEEN_REQUESTS = 1.5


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


def main():
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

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

        if i < len(dataset):
            time.sleep(SLEEP_BETWEEN_REQUESTS)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\nDone. Records with at least one flag detected: {successful}/{len(dataset)}")
    print(f"Results saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
