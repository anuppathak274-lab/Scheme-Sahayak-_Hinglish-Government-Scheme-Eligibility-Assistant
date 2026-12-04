"""End-to-end pipeline: parse query -> hard eligibility filter -> semantic rank -> answer.

The answer is built ONLY from the structured scheme records (name, benefit text,
documents, matched rules). Nothing is generated freely, so the baseline cannot
hallucinate a scheme. When you plug in an LLM (see README), keep this contract:
the LLM may only rephrase the retrieved records and must cite scheme names.
"""
from dataclasses import dataclass, field
from typing import List, Optional

from .eligibility import FIELD_LABELS, check
from .query_parser import parse_query
from .retriever import TfidfRetriever, load_schemes

ELIGIBLE_BOOST = 0.05


@dataclass
class Match:
    scheme: dict
    status: str
    score: float
    missing: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)


class SchemeAssistant:
    def __init__(self, schemes: Optional[List[dict]] = None):
        self.schemes = schemes or load_schemes()
        self.retriever = TfidfRetriever(self.schemes).fit()

    # ---- the three systems compared in evaluation -------------------------------------
    def keyword_only(self, query: str, k: int = 5) -> List[dict]:
        """Baseline A: plain retrieval, no parsing, no eligibility rules."""
        return [s for s, _ in self.retriever.search(query, k)]

    def recommend(self, query: str, k: int = 5, profile: Optional[dict] = None) -> List[Match]:
        """System B: parse -> filter by hard rules -> rank survivors by relevance."""
        profile = profile if profile is not None else parse_query(query)
        scores = self.retriever.scores(query)
        out: List[Match] = []
        for i, s in enumerate(self.schemes):
            res = check(s, profile)
            if res.status == "excluded":
                continue
            out.append(Match(s, res.status, float(scores[i]), res.missing, res.reasons))
        # Relevance leads; a confirmed-eligible scheme gets only a small boost so that an
        # unrelated eligible scheme never outranks the topic the user actually asked about.
        out.sort(key=lambda m: -(m.score + (ELIGIBLE_BOOST if m.status == "eligible" else 0.0)))
        return out[:k]

    # ---- presentation ------------------------------------------------------------------
    def answer(self, query: str, k: int = 5) -> str:
        profile = parse_query(query)
        known = {key: v for key, v in profile.items() if v is not None}
        matches = self.recommend(query, k, profile)
        lines = []
        if known:
            lines.append("Understood: " + ", ".join(f"{FIELD_LABELS[key]} = {v}" for key, v in known.items()))
        else:
            lines.append("I could not pick out your age, income, state or occupation from that message.")
        if not matches:
            lines.append("No scheme in the database matches this profile.")
            return "\n".join(lines)
        for m in matches:
            tag = "Eligible" if m.status == "eligible" else "Possibly eligible"
            lines.append(f"\n{m.scheme['name']} [{tag}]")
            lines.append(f"  {m.scheme['description']}")
            lines.append("  Documents: " + ", ".join(m.scheme["documents"]))
            if m.missing:
                lines.append("  To confirm, tell me your: " + ", ".join(FIELD_LABELS[x] for x in m.missing))
        lines.append("\nAlways confirm final eligibility on the official scheme portal before applying.")
        return "\n".join(lines)
