from __future__ import annotations
from dataclasses import dataclass

from src.nlp       import IntentClassifier, BertNER, ProfileExtractor
from src.retriever import DenseRetriever, RuleEngine
from src.generator import ResponseGenerator


@dataclass
class PipelineResult:
    response     : str
    intent       : str
    intent_conf  : float
    model_used   : str
    profile      : dict
    top_schemes  : list[dict]
    raw_scores   : dict


class PublicServicePipeline:
    _instance = None

    @classmethod
    def get(cls) -> "PublicServicePipeline":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        print("\n[Pipeline] Initialising components...")
        self.intent_clf  = IntentClassifier()
        self.ner         = BertNER()
        self.profile_ext = ProfileExtractor(ner=self.ner)
        self.retriever   = DenseRetriever()
        self.rule_engine = RuleEngine()
        self.generator   = ResponseGenerator()
        print("[Pipeline] All components ready.\n")

    def run(self, query: str, response_lang: str = "en") -> PipelineResult:
        # response_lang passed from app.py based on detected voice language

        intent_result = self.intent_clf.predict(query)
        profile       = self.profile_ext.extract(query)

        top_k     = 5 if intent_result.intent == "grievance" else 20
        retrieved = self.retriever.search(query, top_k=top_k)
        top_schemes = self.rule_engine.rank(retrieved, profile, top_n=5)

        response = self.generator.generate(
            query         = query,
            schemes       = top_schemes if intent_result.intent != "grievance" else [],
            intent        = intent_result.intent,
            profile_dict  = profile.to_dict(),
            response_lang = response_lang,   # pass lang here
        )

        return PipelineResult(
            response    = response,
            intent      = intent_result.intent,
            intent_conf = intent_result.confidence,
            model_used  = intent_result.model_used,
            profile     = profile.to_dict(),
            top_schemes = top_schemes,
            raw_scores  = getattr(intent_result, 'all_scores', {}),
        )