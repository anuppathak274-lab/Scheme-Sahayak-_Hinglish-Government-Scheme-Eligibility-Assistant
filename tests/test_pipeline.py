import json
from pathlib import Path

import pytest

from src.eligibility import check
from src.pipeline import SchemeAssistant
from src.query_parser import parse_query
from src.retriever import load_schemes

ROOT = Path(__file__).resolve().parent.parent
HARD = json.loads((ROOT / "data" / "eval_hard.json").read_text(encoding="utf-8"))
SCHEMES = {s["id"]: s for s in load_schemes()}
BY_NAME = {s["name"]: s for s in SCHEMES.values()}


@pytest.fixture(scope="module")
def assistant():
    return SchemeAssistant()


@pytest.mark.parametrize("item", HARD, ids=[h["query"][:40] for h in HARD])
def test_parser_hard_set(item):
    pred = parse_query(item["query"])
    for field, want in item["expect"].items():
        assert pred[field] == want, f"{field}: want {want}, got {pred[field]}"


def test_english_word_up_is_not_uttar_pradesh():
    assert parse_query("I am 30 and moving up in my career")["state"] is None


def test_monthly_income_is_annualised():
    assert parse_query("my salary is 15000 per month")["income"] == 180000


def test_sc_scholarship_excluded_for_general_category():
    profile = {"age": 20, "income": 100000, "state": "Delhi", "gender": "male",
               "social_category": "General", "occupation": "student"}
    assert check(BY_NAME["Post Matric Scholarship for SC Students"], profile).status == "excluded"


def test_state_scheme_excluded_for_other_state():
    profile = {"age": 25, "income": 100000, "state": "Bihar", "gender": "female",
               "social_category": None, "occupation": None}
    assert check(BY_NAME["Delhi Ladli Scheme"], profile).status == "excluded"


def test_age_floor_enforced():
    profile = {"age": 19, "income": 100000, "state": "Maharashtra", "gender": "female",
               "social_category": None, "occupation": None}
    assert check(BY_NAME["Mukhyamantri Majhi Ladki Bahin Yojana"], profile).status == "excluded"


def test_missing_info_is_reported_not_guessed():
    res = check(BY_NAME["PM Kisan Samman Nidhi"], {"age": 40, "income": None, "state": None,
                                                    "gender": None, "social_category": None, "occupation": None})
    assert res.status == "possible" and "occupation" in res.missing


def test_scholarship_query_ranks_scholarships_first(assistant):
    top = assistant.recommend("meri age 24 hai, family income 2 lakh, UP se hoon, kya scholarship milegi?", k=3)
    assert all("Scholarship" in m.scheme["name"] for m in top)


def test_no_ineligible_scheme_is_ever_returned(assistant):
    q = "I am a 45 year old farmer from Bihar, income 1.5 lakh"
    profile = parse_query(q)
    for m in assistant.recommend(q, k=22):
        assert check(m.scheme, profile).status != "excluded"


def test_answer_only_mentions_schemes_in_database(assistant):
    text = assistant.answer("19 saal, ladki, student, OBC, Maharashtra, income 2 lakh", k=5)
    named = [line.split(" [")[0] for line in text.splitlines()
             if line.endswith(("[Eligible]", "[Possibly eligible]"))]
    assert named and all(n in BY_NAME for n in named)
