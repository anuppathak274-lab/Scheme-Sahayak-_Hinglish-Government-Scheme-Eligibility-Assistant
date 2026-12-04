"""Evaluation: compares a plain retrieval baseline against the full pipeline.

Metrics (reported at k = 3 and 5):
  recall@k      share of truly eligible, on-topic schemes found in the top k
  precision@k   share of returned schemes that are truly eligible and on-topic
  wrong-elig    share of returned schemes the user is NOT eligible for (false recommendations;
                the project's analogue of a hallucination rate, since answers are built only
                from retrieved records)
Plus: query-understanding accuracy per extracted field.

Run:  python -m src.evaluate
"""
import json
import sys
from pathlib import Path

from .eligibility import check
from .pipeline import SchemeAssistant
from .query_parser import parse_query

DATA = Path(__file__).resolve().parent.parent / "data" / "eval_questions.json"
FIELDS = ["age", "income", "state", "gender", "social_category", "occupation"]


def parser_accuracy(items):
    hits = {f: 0 for f in FIELDS}
    for it in items:
        pred = parse_query(it["query"])
        for f in FIELDS:
            hits[f] += int(pred[f] == it["profile"][f])
    return {f: hits[f] / len(items) for f in FIELDS}


def evaluate(items, ks=(3, 5)):
    asst = SchemeAssistant()
    by_id = {s["id"]: s for s in asst.schemes}
    systems = {
        "A: retrieval only (no rules)": lambda q, k: [s["id"] for s in asst.keyword_only(q, k)],
        "B: parse + rules + retrieval": lambda q, k: [m.scheme["id"] for m in asst.recommend(q, k)],
    }
    results = {}
    for name, fn in systems.items():
        results[name] = {}
        for k in ks:
            rec = prec = wrong = 0.0
            for it in items:
                exp = set(it["expected_ids"])
                got = fn(it["query"], k)
                rec += len(exp & set(got)) / len(exp)
                prec += (len(exp & set(got)) / len(got)) if got else 0.0
                bad = [g for g in got if check(by_id[g], it["profile"]).status != "eligible"]
                wrong += (len(bad) / len(got)) if got else 0.0
            n = len(items)
            results[name][k] = {"recall": rec / n, "precision": prec / n, "wrong_eligibility": wrong / n}
    return results


def main():
    if not DATA.exists():
        sys.exit("Run: python scripts/generate_eval.py  (creates data/eval_questions.json)")
    items = json.loads(DATA.read_text(encoding="utf-8"))
    print(f"Evaluation set: {len(items)} questions\n")
    print("Query understanding accuracy (exact match per field)")
    for f, v in parser_accuracy(items).items():
        print(f"  {f:16s} {v:6.1%}")
    print("\nRetrieval and eligibility")
    print(f"  {'system':32s} {'k':>2s} {'recall':>8s} {'precision':>10s} {'wrong-elig':>11s}")
    for name, per_k in evaluate(items).items():
        for k, m in per_k.items():
            print(f"  {name:32s} {k:>2d} {m['recall']:8.1%} {m['precision']:10.1%} {m['wrong_eligibility']:11.1%}")


if __name__ == "__main__":
    main()
