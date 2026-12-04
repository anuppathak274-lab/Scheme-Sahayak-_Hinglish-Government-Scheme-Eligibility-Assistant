"""Semantic-ish retrieval over scheme text.

Baseline: TF-IDF over character n-grams. Character n-grams tolerate the spelling
variation that is normal in Hinglish (kisan/kisaan, scholarship/skolarship) and need
no downloaded model, so the project runs fully offline.

To upgrade, implement the same two methods (`fit`, `search`) with multilingual
sentence embeddings + FAISS (see README) and compare both in `src/evaluate.py`.
"""
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "schemes.json"


def load_schemes(path: Path = DATA_PATH) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["schemes"]


def scheme_text(s: dict) -> str:
    return " ".join([s["name"], s["category"], s["description"], s.get("keywords", "")])


class TfidfRetriever:
    def __init__(self, schemes: List[dict]):
        self.schemes = schemes
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True, sublinear_tf=True)
        self.matrix = None

    def fit(self) -> "TfidfRetriever":
        self.matrix = self.vec.fit_transform([scheme_text(s) for s in self.schemes])
        return self

    def scores(self, query: str) -> np.ndarray:
        q = self.vec.transform([query])
        return (self.matrix @ q.T).toarray().ravel()

    def search(self, query: str, k: int = 5) -> List[Tuple[dict, float]]:
        sc = self.scores(query)
        order = np.argsort(-sc)[:k]
        return [(self.schemes[i], float(sc[i])) for i in order]
