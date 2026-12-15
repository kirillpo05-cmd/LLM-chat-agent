import json

from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from baseline import BaselineClassifier


DATASET_PATH = "dataset_200_with answers.json"
LLM_RESULTS_PATH = "llm_results.json"
OUTPUT_PATH = "validation_results.json"


def load_dataset():
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def load_llm_results():
    with open(LLM_RESULTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_metrics(y_true, y_pred):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary"
    )
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def compute_semantic_similarity(llm_test_records, model):
    pairs = [
        (r["expected_answer"], r["predicted_answer"])
        for r in llm_test_records
        if r.get("expected_answer", "")
    ]
    if not pairs:
        return 0.0

    expected_texts = [p[0] for p in pairs]
    predicted_texts = [p[1] for p in pairs]

    expected_embeddings = model.encode(expected_texts)
    predicted_embeddings = model.encode(predicted_texts)

    similarities = [
        cosine_similarity([e], [p])[0][0]
        for e, p in zip(expected_embeddings, predicted_embeddings)
    ]
    return round(float(sum(similarities) / len(similarities)), 4)


def main():
    dataset = load_dataset()

    messages = [r["message"] for r in dataset]
    has_question_labels = [r["has_question"] for r in dataset]
    has_complex_labels = [r["has_complex_content"] for r in dataset]
    record_ids = [r["id"] for r in dataset]

    indices = list(range(len(dataset)))
    combined_labels = [
        (has_question_labels[i], has_complex_labels[i]) for i in indices
    ]
    train_idx, test_idx = train_test_split(
        indices, test_size=0.5, random_state=42, stratify=combined_labels
    )

    train_messages = [messages[i] for i in train_idx]
    train_hq = [has_question_labels[i] for i in train_idx]
    train_hc = [has_complex_labels[i] for i in train_idx]

    test_messages = [messages[i] for i in test_idx]
    test_hq_true = [has_question_labels[i] for i in test_idx]
    test_hc_true = [has_complex_labels[i] for i in test_idx]
    test_ids = {record_ids[i] for i in test_idx}

    classifier = BaselineClassifier()
    classifier.train(train_messages, train_hq, train_hc)
    baseline_preds = classifier.predict_batch(test_messages)

    baseline_hq_pred = [p["has_question"] for p in baseline_preds]
    baseline_hc_pred = [p["has_complex_content"] for p in baseline_preds]

    llm_results = load_llm_results()
    llm_test_map = {r["id"]: r for r in llm_results if r["id"] in test_ids}

    # llm_results.json may cover only part of the dataset (evaluate_llm.py --limit).
    test_records = [dataset[i] for i in test_idx if record_ids[i] in llm_test_map]
    if not test_records:
        raise SystemExit(f"{LLM_RESULTS_PATH} has no messages from the test set; run evaluate_llm.py first.")
    if len(test_records) < len(test_idx):
        print(
            f"NOTE: LLM metrics use {len(test_records)} of {len(test_idx)} test messages "
            f"(the rest are missing from {LLM_RESULTS_PATH}); baseline metrics use all of them."
        )
    llm_hq_true = [r["has_question"] for r in test_records]
    llm_hc_true = [r["has_complex_content"] for r in test_records]
    llm_hq_pred = [llm_test_map[r["id"]]["predicted_has_question"] for r in test_records]
    llm_hc_pred = [llm_test_map[r["id"]]["predicted_has_complex_content"] for r in test_records]
    llm_test_records = [llm_test_map[r["id"]] for r in test_records]

    baseline_hq_metrics = compute_metrics(test_hq_true, baseline_hq_pred)
    baseline_hc_metrics = compute_metrics(test_hc_true, baseline_hc_pred)
    llm_hq_metrics = compute_metrics(llm_hq_true, llm_hq_pred)
    llm_hc_metrics = compute_metrics(llm_hc_true, llm_hc_pred)

    print("Loading sentence-transformers model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    avg_cosine = compute_semantic_similarity(llm_test_records, model)

    print("=" * 60)
    print("VALIDATION RESULTS")
    print("=" * 60)

    print("\n--- has_question classification ---")
    print(f"{'':18s} {'Precision':10s} {'Recall':8s} {'F1-score':8s}")
    print(
        f"{'Baseline (SVM):':<18s} "
        f"{baseline_hq_metrics['precision']:<10.2f}"
        f"{baseline_hq_metrics['recall']:<8.2f}"
        f"{baseline_hq_metrics['f1']:.2f}"
    )
    print(
        f"{'LLM:':<18s} "
        f"{llm_hq_metrics['precision']:<10.2f}"
        f"{llm_hq_metrics['recall']:<8.2f}"
        f"{llm_hq_metrics['f1']:.2f}"
    )

    print("\n--- has_complex_content classification ---")
    print(f"{'':18s} {'Precision':10s} {'Recall':8s} {'F1-score':8s}")
    print(
        f"{'Baseline (SVM):':<18s} "
        f"{baseline_hc_metrics['precision']:<10.2f}"
        f"{baseline_hc_metrics['recall']:<8.2f}"
        f"{baseline_hc_metrics['f1']:.2f}"
    )
    print(
        f"{'LLM:':<18s} "
        f"{llm_hc_metrics['precision']:<10.2f}"
        f"{llm_hc_metrics['recall']:<8.2f}"
        f"{llm_hc_metrics['f1']:.2f}"
    )

    print("\n--- Answer Quality (Semantic Similarity) ---")
    print(f"LLM average cosine similarity: {avg_cosine:.2f}")
    print("(1.0 = perfect match, 0.0 = completely different meaning)")

    print("\n" + "=" * 60)

    validation_results = {
        "has_question": {
            "baseline": baseline_hq_metrics,
            "llm": llm_hq_metrics,
        },
        "has_complex_content": {
            "baseline": baseline_hc_metrics,
            "llm": llm_hc_metrics,
        },
        "answer_quality": {
            "llm_avg_cosine_similarity": avg_cosine,
        },
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(validation_results, f, ensure_ascii=False, indent=2)

    print(f"\nResults saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
