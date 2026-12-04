"""Hard eligibility rules applied BEFORE semantic ranking.

Each scheme constraint is checked against the user's profile:
  - known profile value that violates the rule  -> scheme is excluded
  - profile value missing for a constrained field -> scheme is kept as "possible"
    and the missing field is reported, so the UI can ask a follow-up question
  - everything satisfied                          -> "eligible"
"""
from dataclasses import dataclass, field
from typing import List

FIELD_LABELS = {
    "age": "age",
    "income": "annual family income",
    "state": "state",
    "gender": "gender",
    "social_category": "social category (SC/ST/OBC/General)",
    "occupation": "occupation",
}


@dataclass
class EligibilityResult:
    status: str                      # "eligible" | "possible" | "excluded"
    missing: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)   # why excluded / why matched


def check(scheme: dict, profile: dict) -> EligibilityResult:
    e = scheme["eligibility"]
    missing: List[str] = []
    matched: List[str] = []

    # state
    if scheme["state"] != "All":
        if profile.get("state") is None:
            missing.append("state")
        elif profile["state"] != scheme["state"]:
            return EligibilityResult("excluded", reasons=[f"only for residents of {scheme['state']}"])
        else:
            matched.append(f"state is {scheme['state']}")

    # age
    age = profile.get("age")
    if e.get("min_age") is not None or e.get("max_age") is not None:
        if age is None:
            missing.append("age")
        else:
            if e.get("min_age") is not None and age < e["min_age"]:
                return EligibilityResult("excluded", reasons=[f"minimum age is {e['min_age']}"])
            if e.get("max_age") is not None and age > e["max_age"]:
                return EligibilityResult("excluded", reasons=[f"maximum age is {e['max_age']}"])
            matched.append("age within range")

    # income
    if e.get("max_income") is not None:
        inc = profile.get("income")
        if inc is None:
            missing.append("income")
        elif inc > e["max_income"]:
            return EligibilityResult("excluded", reasons=[f"income limit is Rs {e['max_income']:,}"])
        else:
            matched.append("income within limit")

    # gender
    if e.get("gender", "any") != "any":
        g = profile.get("gender")
        if g is None:
            missing.append("gender")
        elif g != e["gender"]:
            return EligibilityResult("excluded", reasons=[f"only for {e['gender']} applicants"])
        else:
            matched.append("gender matches")

    # social category
    if e.get("social_category"):
        c = profile.get("social_category")
        if c is None:
            missing.append("social_category")
        elif c not in e["social_category"]:
            return EligibilityResult("excluded", reasons=[f"only for {'/'.join(e['social_category'])}"])
        else:
            matched.append(f"category {c} qualifies")

    # occupation
    if e.get("occupation"):
        o = profile.get("occupation")
        if o is None:
            missing.append("occupation")
        elif o not in e["occupation"]:
            return EligibilityResult("excluded", reasons=[f"meant for: {', '.join(e['occupation'])}"])
        else:
            matched.append(f"occupation {o} qualifies")

    if missing:
        return EligibilityResult("possible", missing=missing, reasons=matched)
    return EligibilityResult("eligible", reasons=matched)
