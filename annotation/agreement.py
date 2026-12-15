"""Agreement between two annotators, and the gold dataset built from their labels.

    python annotation/agreement.py labels_anna.json labels_kirill.json
    python annotation/agreement.py labels_anna.json labels_kirill.json --resolved resolved.json --gold dataset_gold.json
    python annotation/agreement.py labels_claude.json --gold dataset_large.json   # one annotator: no agreement

Prints Cohen's kappa and raw agreement for both labels, overall and per language, and
writes every message the annotators disagree on to annotation/disagreements.json.
Decide those together, fill in "question"/"complex" there and pass the file as
--resolved; --gold then writes the final dataset (messages where both agreed, plus the
resolved ones). Messages that are still unresolved are left out and counted.

Kappa reads roughly: below 0.4 weak, 0.4–0.6 moderate, 0.6–0.8 substantial, above 0.8
almost perfect agreement.
"""
import argparse
import json
from pathlib import Path

from sklearn.metrics import cohen_kappa_score

HERE = Path(__file__).resolve().parent
FIELDS = ("question", "complex")


def load_labels(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    labels = {
        message_id: label for message_id, label in data["labels"].items()
        if isinstance(label.get("question"), bool) and isinstance(label.get("complex"), bool)
    }
    return data.get("annotator") or Path(path).stem, labels


def agreement(first, second, ids, field):
    a = [first[i][field] for i in ids]
    b = [second[i][field] for i in ids]
    raw = sum(x == y for x, y in zip(a, b)) / len(ids)
    # Kappa is undefined when both annotators gave a single answer to everything.
    kappa = cohen_kappa_score(a, b) if len(set(a) | set(b)) > 1 else float("nan")
    return kappa, raw


def report(names, first, second, messages):
    ids = [m["id"] for m in messages if m["id"] in first and m["id"] in second]
    print(f"{names[0]} labeled {len(first)}, {names[1]} labeled {len(second)}; both: {len(ids)} of {len(messages)}.\n")
    if not ids:
        return ids
    by_language = {}
    for m in messages:
        if m["id"] in ids:
            by_language.setdefault(m["language"], []).append(m["id"])

    print(f"{'':<12}{'question kappa':>16}{'agree':>8}{'complex kappa':>16}{'agree':>8}{'n':>6}")
    for group, group_ids in [("all", ids)] + sorted(by_language.items()):
        row = f"{group:<12}"
        for field in FIELDS:
            kappa, raw = agreement(first, second, group_ids, field)
            row += f"{kappa:>16.2f}{raw:>8.0%}"
        print(row + f"{len(group_ids):>6}")

    unsure = sum(first[i].get("unsure", False) or second[i].get("unsure", False) for i in ids)
    print(f"\nMarked unsure by at least one annotator: {unsure}")
    return ids


def disagreements(names, first, second, messages, ids):
    out = []
    for m in messages:
        if m["id"] not in ids:
            continue
        a, b = first[m["id"]], second[m["id"]]
        differ = [f for f in FIELDS if a[f] != b[f]]
        if differ:
            out.append({
                "id": m["id"], "language": m["language"], "history": m["history"], "message": m["message"],
                "disagree_on": differ,
                names[0]: {f: a[f] for f in FIELDS} | {"note": a.get("note", "")},
                names[1]: {f: b[f] for f in FIELDS} | {"note": b.get("note", "")},
                # Fill in after discussing; null means not decided yet.
                "question": a["question"] if a["question"] == b["question"] else None,
                "complex": a["complex"] if a["complex"] == b["complex"] else None,
            })
    return out


def build_gold(first, second, messages, ids, resolved):
    gold, left_out = [], 0
    for m in messages:
        if m["id"] not in ids:
            continue
        a, b = first[m["id"]], second[m["id"]]
        decision = resolved.get(m["id"]) or {}
        values = {}
        for field in FIELDS:
            values[field] = a[field] if a[field] == b[field] else decision.get(field)
        if any(v is None for v in values.values()):
            left_out += 1
            continue
        gold.append({
            "id": m["id"], "language": m["language"], "history": m["history"], "message": m["message"],
            "has_question": values["question"], "has_complex_content": values["complex"],
        })
    return gold, left_out


def single_annotator(name, labels, messages, gold_path):
    """Without a second annotator there is no agreement; the labels are used as they are."""
    print(f"Only one annotator ({name}): no agreement can be computed.")
    ids = [m["id"] for m in messages if m["id"] in labels]
    print(f"Labeled: {len(ids)} of {len(messages)}.")
    if gold_path:
        gold, _ = build_gold(labels, labels, messages, ids, {})
        for item in gold:
            item["labeled_by"] = name
        with open(gold_path, "w", encoding="utf-8") as f:
            json.dump(gold, f, ensure_ascii=False, indent=2)
        print(f"Dataset: {len(gold)} messages written to {gold_path} (one annotator, not checked by a second).")


def main():
    parser = argparse.ArgumentParser(description="Inter-annotator agreement")
    parser.add_argument("first")
    parser.add_argument("second", nargs="?", help="second annotator; without it no agreement is computed")
    parser.add_argument("--messages", default=str(HERE / "messages.json"))
    parser.add_argument("--disagreements", default=str(HERE / "disagreements.json"))
    parser.add_argument("--resolved", help="disagreements file with decisions filled in")
    parser.add_argument("--gold", help="write the final labeled dataset here")
    args = parser.parse_args()

    with open(args.messages, encoding="utf-8") as f:
        messages = json.load(f)
    name_a, first = load_labels(args.first)
    if args.second is None:
        single_annotator(name_a, first, messages, args.gold)
        return
    name_b, second = load_labels(args.second)
    if name_a == name_b:
        name_a, name_b = name_a + " (1)", name_b + " (2)"
    names = (name_a, name_b)

    ids = report(names, first, second, messages)
    if not ids:
        return

    found = disagreements(names, first, second, messages, ids)
    with open(args.disagreements, "w", encoding="utf-8") as f:
        json.dump(found, f, ensure_ascii=False, indent=2)
    print(f"{len(found)} disagreements written to {args.disagreements}")

    if args.gold:
        resolved = {}
        if args.resolved:
            with open(args.resolved, encoding="utf-8") as f:
                resolved = {item["id"]: item for item in json.load(f)}
        gold, left_out = build_gold(first, second, messages, ids, resolved)
        with open(args.gold, "w", encoding="utf-8") as f:
            json.dump(gold, f, ensure_ascii=False, indent=2)
        print(f"Gold dataset: {len(gold)} messages written to {args.gold}; {left_out} still undecided and left out.")


if __name__ == "__main__":
    main()
