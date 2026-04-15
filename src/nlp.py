from __future__ import annotations
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    pipeline,
)

MODELS_DIR = Path(__file__).parent.parent / "models"

@dataclass
class UserProfile:
    age        : Optional[int]   = None
    gender     : Optional[str]   = None
    caste      : Optional[str]   = None
    income     : Optional[float] = None
    occupation : Optional[str]   = None
    state      : Optional[str]   = None
    area_type  : Optional[str]   = None
    is_disabled: bool             = False
    raw_query  : str              = ""

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()
                if v is not None and v is not False and v != ""}


@dataclass
class IntentResult:
    intent     : str
    confidence : float
    all_scores : dict = field(default_factory=dict)
    model_used : str  = ""




INTENT_LABELS = ["scheme", "grievance", "both", "general"]
ID2LABEL      = {i: l for i, l in enumerate(INTENT_LABELS)}

_SCHEME_KW    = ["scheme", "yojana", "benefit", "subsidy", "scholarship",
                 "eligib", "apply", "avail", "government help",
                 "fund", "pension", "loan", "ration", "card", "help"]
_GRIEVANCE_KW = ["complaint", "problem", "issue", "not receiv", "pending",
                 "corrupt", "bribe", "delay", "wrong", "file", "report",
                 "cheated", "fraud", "harass", "no response", "not working"]


class IntentClassifier:
  

    def __init__(self):
        finetuned_path = MODELS_DIR / "intent_classifier"

        if finetuned_path.exists():
            print("[IntentClassifier] Loading fine-tuned DistilBERT...")
            self._tokenizer = DistilBertTokenizerFast.from_pretrained(str(finetuned_path))
            self._model     = DistilBertForSequenceClassification.from_pretrained(str(finetuned_path))
            self._model.eval()
            self._mode = "finetuned"
            print("[IntentClassifier] Fine-tuned model loaded.")
        else:
            print("[IntentClassifier] Fine-tuned model not found — using zero-shot NLI.")
            print("[IntentClassifier] Run scripts/train_intent_classifier.py to train it.")
            self._pipe = pipeline(
                "zero-shot-classification",
                model="cross-encoder/nli-MiniLM2-L6-H768",
                device=-1,
            )
            self._labels_verbose = [
                "find or apply for a government scheme or benefit",
                "file a complaint or report a problem with a government service",
                "both find a scheme and file a complaint",
                "general question or greeting",
            ]
            self._label_map = dict(zip(self._labels_verbose, INTENT_LABELS))
            self._mode = "zeroshot"
        print("[IntentClassifier] Ready.")

    def _keyword_prior(self, query: str):
        q = query.lower()
        has_scheme    = any(kw in q for kw in _SCHEME_KW)
        has_grievance = any(kw in q for kw in _GRIEVANCE_KW)
        if has_scheme and has_grievance: return "both"
        if has_grievance: return "grievance"
        if has_scheme:    return "scheme"
        return None

    def _predict_finetuned(self, query: str) -> IntentResult:
        inputs  = self._tokenizer(query, return_tensors="pt",
                                  truncation=True, max_length=128)
        with torch.no_grad():
            logits = self._model(**inputs).logits
        probs      = torch.softmax(logits, dim=-1)[0].tolist()
        top_idx    = int(torch.argmax(logits))
        all_scores = {INTENT_LABELS[i]: round(p, 4) for i, p in enumerate(probs)}
        return IntentResult(
            intent     = ID2LABEL[top_idx],
            confidence = probs[top_idx],
            all_scores = all_scores,
            model_used = "fine-tuned DistilBERT",
        )

    def _predict_zeroshot(self, query: str) -> IntentResult:
        result    = self._pipe(query, self._labels_verbose, multi_label=False)
        top_label = self._label_map[result["labels"][0]]
        top_score = float(result["scores"][0])
        all_scores = {
            self._label_map[lbl]: round(float(sc), 4)
            for lbl, sc in zip(result["labels"], result["scores"])
        }
       
        kw = self._keyword_prior(query)
        if kw and top_score < 0.55:
            top_label = kw
        return IntentResult(
            intent     = top_label,
            confidence = top_score,
            all_scores = all_scores,
            model_used = "zero-shot NLI",
        )

    def predict(self, query: str) -> IntentResult:
        if self._mode == "finetuned":
            result = self._predict_finetuned(query)
            # Still blend with keyword prior for edge cases
            kw = self._keyword_prior(query)
            if kw and result.confidence < 0.5:
                result.intent = kw
            return result
        else:
            return self._predict_zeroshot(query)




class BertNER:
    

    # Map common NER location outputs to Indian state names
    STATE_ALIASES = {
        "up": "Uttar Pradesh", "mp": "Madhya Pradesh", "ap": "Andhra Pradesh",
        "tn": "Tamil Nadu", "wb": "West Bengal", "hp": "Himachal Pradesh",
        "jk": "Jammu And Kashmir", "uk": "Uttarakhand",
    }

    INDIAN_STATES = {
        "andhra pradesh", "arunachal pradesh", "assam", "bihar", "chhattisgarh",
        "goa", "gujarat", "haryana", "himachal pradesh", "jharkhand", "karnataka",
        "kerala", "madhya pradesh", "maharashtra", "manipur", "meghalaya", "mizoram",
        "nagaland", "odisha", "punjab", "rajasthan", "sikkim", "tamil nadu",
        "telangana", "tripura", "uttar pradesh", "uttarakhand", "west bengal",
        "delhi", "chandigarh", "puducherry", "jammu and kashmir", "ladakh",
    }

    def __init__(self):
        print("[BertNER] Loading BERT NER model (dslim/bert-base-NER)...")
        self._pipe = pipeline(
            "ner",
            model="dslim/bert-base-NER",
            aggregation_strategy="simple",
            device=-1,   # CPU
        )
        print("[BertNER] Ready.")

    def extract_locations(self, query: str) -> list[str]:
        """Returns list of location strings found in query."""
        try:
            entities = self._pipe(query)
            locs = [
                e["word"].strip()
                for e in entities
                if e["entity_group"] == "LOC" and len(e["word"].strip()) > 2
            ]
            return locs
        except Exception:
            return []

    def detect_state(self, query: str) -> Optional[str]:
        """
        Tries to detect an Indian state from the query using:
        1. BERT NER location extraction
        2. Fallback: direct string matching
        """
        # BERT NER pass
        locs = self.extract_locations(query)
        for loc in locs:
            loc_lower = loc.lower()
            # Check aliases
            if loc_lower in self.STATE_ALIASES:
                return self.STATE_ALIASES[loc_lower]
            # Check full state names
            for state in self.INDIAN_STATES:
                if loc_lower in state or state in loc_lower:
                    return state.title()

        # Fallback: direct string match
        q_lower = query.lower()
        for state in self.INDIAN_STATES:
            if state in q_lower:
                return state.title()

        return None




CASTE_MAP = {
    "sc": "SC", "scheduled caste": "SC", "dalit": "SC",
    "st": "ST", "scheduled tribe": "ST", "tribal": "ST", "adivasi": "ST",
    "obc": "OBC", "other backward": "OBC",
    "ews": "EWS", "economically weaker": "EWS",
    "general": "General", "unreserved": "General",
    "minority": "Minority", "muslim": "Minority", "christian": "Minority",
    "sikh": "Minority", "parsi": "Minority",
}

OCCUPATION_MAP = {
    "farmer": "farmer", "kisan": "farmer", "agriculture": "farmer",
    "student": "student", "studying": "student", "school": "student", "college": "student",
    "worker": "worker", "labour": "worker", "labourer": "worker", "daily wage": "worker",
    "unemployed": "unemployed", "looking for work": "unemployed",
    "entrepreneur": "entrepreneur", "business": "entrepreneur", "self-employed": "entrepreneur",
    "senior citizen": "senior_citizen", "retired": "senior_citizen", "old age": "senior_citizen",
    "widow": "woman", "pregnant": "woman",
    "disabled": "disabled", "handicap": "disabled", "divyang": "disabled",
}


class ProfileExtractor:
    """
    Combines BERT-NER (for location/state detection) with
    regex patterns (for age, income, caste, occupation).

    BERT-NER handles the hardest part — state detection from
    natural language — while regex handles structured fields.
    """

    def __init__(self, ner: BertNER):
        self._ner = ner

    def extract(self, query: str) -> UserProfile:
        q       = query.lower().strip()
        profile = UserProfile(raw_query=query)

        # ── Age ──────────────────────────────────────────────────────
        age_match = re.search(
            r'\b(\d{1,2})\s*(?:years?\s*old|yr|yrs|year\s*old|age)\b'
            r'|(?:age|aged|am)\s+(\d{1,2})\b', q
        )
        if age_match:
            profile.age = int(next(g for g in age_match.groups() if g))

        # ── Income ───────────────────────────────────────────────────
        income_match = re.search(
            r'(?:income|earn|salary|lakh|₹|rs\.?)\s*[:\-]?\s*'
            r'(\d+(?:\.\d+)?)\s*(?:lakh|l|lac)?', q
        )
        if income_match:
            val = float(income_match.group(1))
            profile.income = val if val <= 100 else val / 100

        
        if any(w in q for w in ["female", "woman", "women", "girl", "widow", "she ", "her "]):
            profile.gender = "female"
        elif any(w in q for w in ["male", "man", "men", "boy", "he ", "his "]):
            profile.gender = "male"

       
        for kw, val in CASTE_MAP.items():
            if kw in q:
                profile.caste = val
                break

       
        for kw, val in OCCUPATION_MAP.items():
            if kw in q:
                profile.occupation = val
                if val == "disabled":
                    profile.is_disabled = True
                break

       
        profile.state = self._ner.detect_state(query)

       
        if any(w in q for w in ["rural", "village", "gram", "panchayat"]):
            profile.area_type = "rural"
        elif any(w in q for w in ["urban", "city", "town", "municipal"]):
            profile.area_type = "urban"

       
        if any(w in q for w in ["bpl", "below poverty", "ration card"]):
            if not profile.caste:
                profile.caste = "EWS"
            if not profile.income:
                profile.income = 1.0

        return profile