"""Generate a synthetic evaluation set of English / Hindi-Roman / Hinglish queries.

Each query is built from a known "true profile" and one topic. The ground truth is the
set of schemes in that topic's category for which the FULL profile is eligible.

IMPORTANT (be honest about this in your report): because ground truth comes from the same
rule table the system uses, this set measures query understanding + retrieval + filtering.
It does NOT validate that the rules match real government criteria. For that, hand-label
50+ real queries against official scheme documents and add them to data/eval_questions.json.

Usage:  python scripts/generate_eval.py --n 200 --seed 42
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.eligibility import check          # noqa: E402
from src.query_parser import STATES        # noqa: E402
from src.retriever import load_schemes     # noqa: E402

AGE = ["I am {v} years old", "meri age {v} hai", "main {v} saal ka hoon", "age {v}", "meri umar {v} saal hai"]
INCOME = ["family income {v}", "meri family ki income {v} hai", "annual income {v}", "ghar ki aay {v} hai"]
STATE = ["I am from {v}", "{v} se hoon", "I live in {v}", "{v} mein rehta hoon"]
GENDER = {"female": ["I am a woman", "main ek ladki hoon", "main mahila hoon"],
          "male": ["I am a man", "main ladka hoon", "main aadmi hoon"]}
CATEGORY = ["{v} category", "main {v} category se hoon", "I belong to {v} category"]
OCC = {"farmer": ["I am a farmer", "main kisan hoon"],
       "student": ["I am a student", "main student hoon"],
       "unemployed": ["I am unemployed", "main berozgar hoon"],
       "entrepreneur": ["I run a small business", "mera chota sa business hai"],
       "artisan": ["I am a carpenter", "main karigar hoon"],
       "vendor": ["I am a street vendor", "main thela lagata hoon"],
       "worker": ["I am a daily wage worker", "main mazdoor hoon"]}
TOPIC = {
    "education": ["Which scholarship can I get?", "kya scholarship milegi?"],
    "business": ["Can I get a collateral free loan?", "loan chahiye, koi yojana hai?"],
    "pension": ["Am I eligible for any pension scheme?", "koi pension yojana milegi?"],
    "housing": ["Is there a housing scheme for me?", "ghar ke liye koi yojana hai?"],
    "health": ["Is there a health insurance scheme?", "ilaj ke liye koi scheme hai?"],
    "agriculture": ["Is there any crop insurance scheme?", "fasal bima jaisi koi yojana hai?"],
    "employment": ["Any skill training scheme?", "training wali koi scheme batao"],
    "women": ["Is there a welfare scheme for me?", "mere liye koi yojana hai?"],
}


def fmt_income(v: int, rng: random.Random) -> str:
    style = rng.choice(["lakh", "plain", "indian", "monthly"])
    if style == "lakh" and v % 50000 == 0:
        return f"{v / 100000:g} lakh"
    if style == "indian":
        s = str(v)
        return f"Rs {s[:-5]},{s[-5:-3]},{s[-3:]}" if len(s) > 5 else f"Rs {s[:-3]},{s[-3:]}"
    if style == "monthly" and v % 12000 == 0:
        return f"{v // 12} per month"
    return str(v)


def make_profile(rng: random.Random, state_pool):
    occ = rng.choice(list(OCC))
    age = {"student": rng.randint(16, 27), "unemployed": rng.randint(18, 40)}.get(occ, rng.randint(18, 65))
    return {
        "age": age,
        "income": rng.choice([50000, 96000, 120000, 180000, 250000, 300000, 450000, 600000, 1200000]),
        "state": rng.choice(state_pool),
        "gender": rng.choice(["female", "male"]),
        "social_category": rng.choice(["SC", "ST", "OBC", "EWS", "General"]),
        "occupation": occ,
    }


def render(profile: dict, topic: str, rng: random.Random) -> str:
    st = profile["state"]
    st_txt = "UP" if st == "Uttar Pradesh" and rng.random() < 0.5 else st
    parts = [
        rng.choice(AGE).format(v=profile["age"]),
        rng.choice(INCOME).format(v=fmt_income(profile["income"], rng)),
        rng.choice(STATE).format(v=st_txt),
        rng.choice(GENDER[profile["gender"]]),
        rng.choice(CATEGORY).format(v=profile["social_category"]),
        rng.choice(OCC[profile["occupation"]]),
    ]
    rng.shuffle(parts)
    return ", ".join(parts) + ". " + rng.choice(TOPIC[topic])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(ROOT / "data" / "eval_questions.json"))
    args = ap.parse_args()

    rng = random.Random(args.seed)
    schemes = load_schemes()
    state_pool = ["Uttar Pradesh", "Delhi", "Bihar", "Maharashtra", "Rajasthan", "Gujarat", "Karnataka"]
    state_pool += [s for s in STATES if s not in state_pool][:6]

    items = []
    while len(items) < args.n:
        profile = make_profile(rng, state_pool)
        topic = rng.choice(list(TOPIC))
        if topic == "women" and profile["gender"] != "female":
            continue
        expected = [s["id"] for s in schemes
                    if s["category"] == topic and check(s, profile).status == "eligible"]
        if not expected:
            continue
        items.append({"query": render(profile, topic, rng), "topic": topic,
                      "profile": profile, "expected_ids": expected})

    Path(args.out).write_text(json.dumps(items, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(items)} questions to {args.out}")


if __name__ == "__main__":
    main()
