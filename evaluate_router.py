"""Compare LLM pre-filters (routers): how many LLM calls they save and what they cost.

Runs offline, without calling a model:
- English set: the test half of the labeled dataset, with the saved LLM predictions
  from llm_results.json, so the F1 change is measured, not estimated.
- Multilingual set (dataset_multilingual.json): no saved LLM predictions, so it
  reports skipped calls and wrongly skipped messages only.

Routers: the small-talk word list used by the app (router.py), and the TF-IDF + SVM
baseline at two thresholds.
"""
import json

from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from baseline import BaselineClassifier
from router import is_small_talk

DATASET_PATH = "dataset_200_with answers.json"
MULTILINGUAL_PATH = "dataset_multilingual.json"
LLM_RESULTS_PATH = "llm_results.json"


def load(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def train_svm(train_records):
    classifier = BaselineClassifier()
    classifier.train(
        [r["message"] for r in train_records],
        [r["has_question"] for r in train_records],
        [r["has_complex_content"] for r in train_records],
    )
    return classifier


def svm_router(classifier, threshold):
    """Skip when both SVM scores are below the threshold (confident "no")."""
    def skip(message):
        question = classifier._pipeline_question.decision_function([message])[0]
        complex_ = classifier._pipeline_complex.decision_function([message])[0]
        return max(question, complex_) < threshold
    return skip


def needs_annotation(record):
    return record["has_question"] or record["has_complex_content"]


def evaluate(records, skip, llm_predictions=None):
    skipped = [skip(r["message"]) for r in records]
    row = {
        "saved": sum(skipped) / len(records),
        "wrong": sum(s and needs_annotation(r) for s, r in zip(skipped, records)),
    }
    if llm_predictions is not None:
        for label in ("has_question", "has_complex_content"):
            truth = [r[label] for r in records]
            predicted = [
                False if s else llm_predictions[r["id"]]["predicted_" + label]
                for s, r in zip(skipped, records)
            ]
            row[label] = f1_score(truth, predicted)
    return row


def main():
    dataset = load(DATASET_PATH)
    multilingual = load(MULTILINGUAL_PATH)
    llm = {r["id"]: r for r in load(LLM_RESULTS_PATH)}

    labels = [(r["has_question"], r["has_complex_content"]) for r in dataset]
    train, test = train_test_split(dataset, test_size=0.5, random_state=42, stratify=labels)
    classifier = train_svm(train)

    routers = {
        "no router (LLM only)": lambda message: False,
        "small-talk list": is_small_talk,
        "SVM, threshold 0": svm_router(classifier, 0.0),
        "SVM, threshold -0.25": svm_router(classifier, -0.25),
    }

    print(f"English test set ({len(test)} messages, LLM predictions from {LLM_RESULTS_PATH})")
    print(f"{'router':<24}{'LLM calls saved':>16}{'wrongly skipped':>17}{'F1 question':>13}{'F1 complex':>12}")
    for name, skip in routers.items():
        row = evaluate(test, skip, llm)
        print(f"{name:<24}{row['saved']:>16.0%}{row['wrong']:>17}"
              f"{row['has_question']:>13.3f}{row['has_complex_content']:>12.3f}")

    print(f"\nMultilingual set ({len(multilingual)} messages in English, Russian and Latvian)")
    print(f"{'router':<24}{'LLM calls saved':>16}{'wrongly skipped':>17}")
    for name, skip in routers.items():
        row = evaluate(multilingual, skip)
        print(f"{name:<24}{row['saved']:>16.0%}{row['wrong']:>17}")
    simple = sum(not needs_annotation(r) for r in multilingual) / len(multilingual)
    print(f"(messages that need no annotation: {simple:.0%}, the most any router can save)")


if __name__ == "__main__":
    main()
