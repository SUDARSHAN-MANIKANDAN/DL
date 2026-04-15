
from __future__ import annotations
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from src.nlp import UserProfile

MODELS_DIR = Path(__file__).parent.parent / "models"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class DenseRetriever:
    

    def __init__(self):
        index_path = MODELS_DIR / "schemes.index"
        meta_path  = MODELS_DIR / "schemes_meta.pkl"

        if not index_path.exists():
            raise FileNotFoundError(
                "FAISS index not found. Run: python scripts/build_index.py"
            )

        print("[Retriever] Loading FAISS index and encoder...")
        self._index   = faiss.read_index(str(index_path))
        self._encoder = SentenceTransformer(MODEL_NAME)
        with open(meta_path, "rb") as f:
            self._schemes = pickle.load(f)
        print(f"[Retriever] Ready. {self._index.ntotal} schemes indexed.")

    def search(self, query: str, top_k: int = 20) -> list[dict]:
       
        vec = self._encoder.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)

        scores, indices = self._index.search(vec, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            scheme = dict(self._schemes[idx])   # copy
            scheme["score"] = float(score)
            results.append(scheme)

        return results



_INCOME_THRESHOLDS = {
    "EWS"    : 3.0,
    "SC"     : 2.5,
    "ST"     : 2.5,
    "OBC"    : 8.0,
    "Minority": 5.0,
}


_OCCUPATION_TAGS = {
    "farmer"        : ["farmer", "kisan", "agriculture", "fisheries", "animal husbandry"],
    "student"       : ["student", "scholar", "education", "school", "college", "fellowship"],
    "worker"        : ["worker", "labour", "artisan", "weaver", "msme"],
    "entrepreneur"  : ["entrepreneur", "business", "startup", "msme", "mudra"],
    "senior_citizen": ["senior", "old age", "pension", "elderly", "aged"],
    "woman"         : ["women", "girl", "female", "widow", "maternity", "mother"],
    "disabled"      : ["disabled", "handicap", "divyang", "pwd"],
    "unemployed"    : ["employment", "job", "skill", "training", "apprentice"],
}


def _match_score(scheme: dict, profile: UserProfile) -> float:
    
    score   = 0.0
    reasons = []
    tags_lower = (scheme.get("tags", "") + " " + scheme.get("description", "")).lower()
    name_lower = scheme.get("name", "").lower()
    text = tags_lower + " " + name_lower

  
    if profile.occupation and profile.occupation in _OCCUPATION_TAGS:
        for keyword in _OCCUPATION_TAGS[profile.occupation]:
            if keyword in text:
                score += 0.25
                break

    if profile.caste:
        caste_lower = profile.caste.lower()
        if caste_lower in text or profile.caste in tags_lower:
            score += 0.2


    if profile.gender == "female":
        if any(w in text for w in ["women", "girl", "female", "widow", "mahila"]):
            score += 0.15
    elif profile.gender == "male":
       
        if "women" not in text and "girl" not in text:
            score += 0.05


    if profile.state:
        scheme_level = scheme.get("level", "Central")
        if scheme_level == "Central":
            score += 0.1   
        elif profile.state.lower() in text:
            score += 0.15


    if profile.area_type == "rural" and any(w in text for w in ["rural", "village", "gram"]):
        score += 0.1
    elif profile.area_type == "urban" and any(w in text for w in ["urban", "city", "town"]):
        score += 0.1

    if profile.is_disabled and any(w in text for w in ["disabled", "divyang", "pwd", "handicap"]):
        score += 0.15

    return min(score, 1.0)


def _hard_filter(scheme: dict, profile: UserProfile) -> bool:
    
    tags_lower = (scheme.get("tags", "") + " " + scheme.get("description", "")).lower()

   
    if profile.gender == "male":
        if all(w in tags_lower for w in ["women", "only"]):
            return False
        if "widow" in tags_lower and "widow" not in (profile.raw_query or "").lower():
            return False

    return True


class RuleEngine:
   

    def rank(
        self,
        schemes: list[dict],
        profile: UserProfile,
        top_n: int = 5,
    ) -> list[dict]:
      
        eligible = [s for s in schemes if _hard_filter(s, profile)]

        for scheme in eligible:
            match = _match_score(scheme, profile)
            retrieval = scheme.get("score", 0.5)
            scheme["final_score"] = 0.6 * retrieval + 0.4 * match
            scheme["match_score"] = match

        eligible.sort(key=lambda s: s["final_score"], reverse=True)
        return eligible[:top_n]
