"""
research_evaluate.py
====================
Research paper evaluation — compares 4 models on retrieval, intent, latency.

Models:
  M1 — TF-IDF + Cosine Similarity (pure baseline, no DL)
  M2 — BM25 + Zero-shot NLI intent (no fine-tuning, no rule engine)
  M3 — SBERT + FAISS only (no rule engine, no profile filtering)
  M4 — Full pipeline (SBERT + FAISS + RuleEngine + DistilBERT + gemma2:2b)

Run:
  python research_evaluate.py

Output:
  - Prints full comparison table to console
  - Saves results to research_results.json
"""

import sys
import json
import time
import pickle
import numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, str(Path(__file__).parent))

# ─────────────────────────────────────────────────────────
# TEST QUERIES — ground truth for retrieval evaluation
# Each entry: (query, expected_keyword_in_scheme_name)
# ─────────────────────────────────────────────────────────
RETRIEVAL_TEST = [
    ("PM Kisan farmer income support scheme",                    "PM-Kisan"),
    ("scholarship for SC students higher education college",     "scholarship"),
    ("health insurance poor families Ayushman",                  "Ayushman"),
    ("skill development training unemployed youth",              "skill"),
    ("housing scheme economically weaker section BPL",          "housing"),
    ("maternity benefit scheme pregnant women",                  "maternity"),
    ("old age pension senior citizen",                           "pension"),
    ("free ration food grain BPL family",                        "ration"),
    ("mudra loan small business self employed",                  "Mudra"),
    ("disability scheme divyang handicap benefit",               "disabled"),
]

# ─────────────────────────────────────────────────────────
# INTENT TEST — ground truth labels
# ─────────────────────────────────────────────────────────
INTENT_TEST = [
    ("What farming subsidy can I get in Bihar?",                      "scheme"),
    ("My PM-Kisan payment is pending for 3 months.",                  "grievance"),
    ("I need a scholarship and also want to report my college.",       "both"),
    ("Hello, who are you?",                                            "general"),
    ("I am SC student looking for scholarship in Tamil Nadu",          "scheme"),
    ("The ration shop is cheating us.",                                "grievance"),
    ("Looking for health scheme for pregnant women",                   "scheme"),
    ("My pension has not arrived. I want to complain too.",            "both"),
    ("What is the government?",                                        "general"),
    ("I am unemployed youth from Rajasthan, 22 years old OBC.",        "scheme"),
    ("The hospital refused to accept my Ayushman card.",               "grievance"),
    ("Need skill training and housing scheme for daily wage worker.",  "scheme"),
    ("I am a 35 year old SC farmer from Bihar.",                       "scheme"),
    ("Electricity department not responding to my complaint.",         "grievance"),
    ("Water supply problem in our village.",                           "grievance"),
]

MODELS_DIR = Path(__file__).parent / "models"
META_PATH  = MODELS_DIR / "schemes_meta.pkl"


# ─────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────

def load_schemes():
    with open(META_PATH, "rb") as f:
        return pickle.load(f)


def hits_at_k(results, keyword, k):
    names = [r.get("name", "").lower() for r in results[:k]]
    return int(any(keyword.lower() in n for n in names))


def mrr_score(results, keyword):
    for rank, r in enumerate(results, 1):
        if keyword.lower() in r.get("name", "").lower():
            return 1.0 / rank
    return 0.0


def build_scheme_texts(schemes):
    texts = []
    for s in schemes:
        parts = [
            s.get("name", ""), s.get("name", ""), s.get("name", ""),
            s.get("description", ""), s.get("sector", ""),
            s.get("ministry", ""), s.get("tags", ""), s.get("level", ""),
        ]
        texts.append(" ".join(p for p in parts if p).strip())
    return texts


def evaluate_retrieval(results_fn, label):
    """
    results_fn: callable(query) -> list of scheme dicts
    Returns dict of metrics.
    """
    h1, h3, h5, mrr_total = 0, 0, 0, 0.0
    latencies = []

    for query, keyword in RETRIEVAL_TEST:
        t0 = time.time()
        results = results_fn(query)
        latencies.append(time.time() - t0)

        h1    += hits_at_k(results, keyword, 1)
        h3    += hits_at_k(results, keyword, 3)
        h5    += hits_at_k(results, keyword, 5)
        mrr_total += mrr_score(results, keyword)

    n = len(RETRIEVAL_TEST)
    return {
        "model"       : label,
        "recall@1"    : round(h1 / n, 3),
        "recall@3"    : round(h3 / n, 3),
        "recall@5"    : round(h5 / n, 3),
        "mrr"         : round(mrr_total / n, 3),
        "avg_latency" : round(sum(latencies) / len(latencies), 4),
    }


def evaluate_intent(predict_fn, label):
    correct = 0
    per_class = {"scheme": [0,0], "grievance": [0,0], "both": [0,0], "general": [0,0]}
    # [correct, total]

    for query, expected in INTENT_TEST:
        predicted = predict_fn(query)
        if predicted == expected:
            correct += 1
            per_class[expected][0] += 1
        per_class[expected][1] += 1

    accuracy = round(correct / len(INTENT_TEST), 3)
    per_class_acc = {k: round(v[0]/v[1], 2) if v[1] > 0 else 0 for k, v in per_class.items()}

    return {
        "model"         : label,
        "accuracy"      : accuracy,
        "per_class_acc" : per_class_acc,
    }


# ─────────────────────────────────────────────────────────
# MODEL 1 — TF-IDF + COSINE SIMILARITY
# ─────────────────────────────────────────────────────────

class TFIDFRetriever:
    def __init__(self, schemes):
        self.schemes = schemes
        texts = build_scheme_texts(schemes)
        print("  [M1] Fitting TF-IDF vectorizer...")
        self.vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
        self.matrix     = self.vectorizer.fit_transform(texts)  # (N, vocab)
        print(f"  [M1] TF-IDF matrix shape: {self.matrix.shape}")

    def search(self, query, top_k=5):
        qvec    = self.vectorizer.transform([query])
        scores  = cosine_similarity(qvec, self.matrix)[0]  # (N,)
        indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in indices:
            s = dict(self.schemes[idx])
            s["score"] = float(scores[idx])
            results.append(s)
        return results


# Simple keyword-based intent for M1 (no DL)
def tfidf_intent(query):
    q = query.lower()
    has_scheme    = any(w in q for w in ["scheme", "yojana", "benefit", "subsidy",
                                          "scholarship", "eligib", "apply", "help",
                                          "pension", "loan", "ration", "fund"])
    has_grievance = any(w in q for w in ["complaint", "problem", "issue", "not receiv",
                                          "pending", "corrupt", "bribe", "delay",
                                          "cheating", "fraud", "refused"])
    if has_scheme and has_grievance: return "both"
    if has_grievance: return "grievance"
    if has_scheme:    return "scheme"
    return "general"


# ─────────────────────────────────────────────────────────
# MODEL 2 — BM25 + ZERO-SHOT NLI
# ─────────────────────────────────────────────────────────

class BM25Retriever:
    """
    BM25 implementation from scratch.
    BM25 score = IDF(t) * (tf * (k1+1)) / (tf + k1*(1 - b + b*dl/avgdl))
    k1=1.5, b=0.75 are standard defaults.
    """
    def __init__(self, schemes, k1=1.5, b=0.75):
        self.schemes = schemes
        self.k1 = k1
        self.b  = b
        texts   = build_scheme_texts(schemes)
        self.corpus = [t.lower().split() for t in texts]
        self.N      = len(self.corpus)
        self.avgdl  = sum(len(d) for d in self.corpus) / self.N

        # Build IDF
        from collections import Counter
        df = Counter()
        for doc in self.corpus:
            for term in set(doc):
                df[term] += 1
        self.idf = {
            term: np.log((self.N - freq + 0.5) / (freq + 0.5) + 1)
            for term, freq in df.items()
        }
        # Build TF per doc
        self.tf = [Counter(doc) for doc in self.corpus]
        print(f"  [M2] BM25 index built. Vocab size: {len(self.idf)}")

    def score(self, query_terms, doc_idx):
        dl  = len(self.corpus[doc_idx])
        tf  = self.tf[doc_idx]
        score = 0.0
        for term in query_terms:
            if term not in self.idf:
                continue
            f   = tf.get(term, 0)
            num = f * (self.k1 + 1)
            den = f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            score += self.idf[term] * num / den
        return score

    def search(self, query, top_k=5):
        terms   = query.lower().split()
        scores  = [(i, self.score(terms, i)) for i in range(self.N)]
        scores.sort(key=lambda x: x[1], reverse=True)
        results = []
        for idx, sc in scores[:top_k]:
            s = dict(self.schemes[idx])
            s["score"] = float(sc)
            results.append(s)
        return results


def load_zeroshot_intent():
    from transformers import pipeline
    print("  [M2] Loading zero-shot NLI model...")
    pipe = pipeline("zero-shot-classification",
                    model="cross-encoder/nli-MiniLM2-L6-H768", device=-1)
    labels_verbose = [
        "find or apply for a government scheme or benefit",
        "file a complaint or report a problem with a government service",
        "both find a scheme and file a complaint",
        "general question or greeting",
    ]
    label_map = {
        "find or apply for a government scheme or benefit"           : "scheme",
        "file a complaint or report a problem with a government service": "grievance",
        "both find a scheme and file a complaint"                    : "both",
        "general question or greeting"                               : "general",
    }
    def predict(query):
        result = pipe(query, labels_verbose, multi_label=False)
        return label_map[result["labels"][0]]
    return predict


# ─────────────────────────────────────────────────────────
# MODEL 3 — SBERT + FAISS (no rule engine)
# ─────────────────────────────────────────────────────────

def load_sbert_faiss(schemes):
    import faiss
    from sentence_transformers import SentenceTransformer

    index_path = MODELS_DIR / "schemes.index"
    print("  [M3] Loading SBERT + FAISS...")
    index   = faiss.read_index(str(index_path))
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    def search(query, top_k=5):
        vec = encoder.encode([query], normalize_embeddings=True,
                             convert_to_numpy=True).astype(np.float32)
        scores, indices = index.search(vec, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0: continue
            s = dict(schemes[idx])
            s["score"] = float(score)
            results.append(s)
        return results

    return search


def load_finetuned_intent():
    import torch
    from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

    model_path = MODELS_DIR / "intent_classifier"
    INTENT_LABELS = ["scheme", "grievance", "both", "general"]

    if not model_path.exists():
        print("  [M3/M4] Fine-tuned model not found, using keyword baseline for intent.")
        return tfidf_intent

    print("  [M3/M4] Loading fine-tuned DistilBERT intent classifier...")
    tokenizer = DistilBertTokenizerFast.from_pretrained(str(model_path))
    model     = DistilBertForSequenceClassification.from_pretrained(str(model_path))
    model.eval()

    def predict(query):
        inputs = tokenizer(query, return_tensors="pt", truncation=True, max_length=128)
        with torch.no_grad():
            logits = model(**inputs).logits
        idx = int(logits.argmax())
        return INTENT_LABELS[idx]

    return predict


# ─────────────────────────────────────────────────────────
# MODEL 4 — FULL PIPELINE
# ─────────────────────────────────────────────────────────

def load_full_pipeline():
    from src.retriever import DenseRetriever, RuleEngine
    from src.nlp import IntentClassifier, BertNER, ProfileExtractor

    print("  [M4] Loading full pipeline components...")
    retriever   = DenseRetriever()
    rule_engine = RuleEngine()
    ner         = BertNER()
    profile_ext = ProfileExtractor(ner=ner)
    intent_clf  = IntentClassifier()

    def search(query, top_k=5):
        profile   = profile_ext.extract(query)
        retrieved = retriever.search(query, top_k=20)
        ranked    = rule_engine.rank(retrieved, profile, top_n=top_k)
        return ranked

    def intent(query):
        return intent_clf.predict(query).intent

    return search, intent


# ─────────────────────────────────────────────────────────
# PRINT HELPERS
# ─────────────────────────────────────────────────────────

def print_retrieval_table(results):
    print("\n" + "=" * 75)
    print("RETRIEVAL EVALUATION")
    print("=" * 75)
    print(f"{'Model':<35} {'R@1':>6} {'R@3':>6} {'R@5':>6} {'MRR':>6} {'Latency':>10}")
    print("-" * 75)
    for r in results:
        print(f"{r['model']:<35} {r['recall@1']:>6.1%} {r['recall@3']:>6.1%} "
              f"{r['recall@5']:>6.1%} {r['mrr']:>6.3f} {r['avg_latency']:>9.3f}s")
    print("=" * 75)


def print_intent_table(results):
    print("\n" + "=" * 75)
    print("INTENT CLASSIFICATION EVALUATION")
    print("=" * 75)
    print(f"{'Model':<35} {'Accuracy':>9} {'scheme':>8} {'grievance':>10} {'both':>6} {'general':>8}")
    print("-" * 75)
    for r in results:
        pc = r["per_class_acc"]
        print(f"{r['model']:<35} {r['accuracy']:>9.1%} "
              f"{pc.get('scheme',0):>8.1%} {pc.get('grievance',0):>10.1%} "
              f"{pc.get('both',0):>6.1%} {pc.get('general',0):>8.1%}")
    print("=" * 75)


# ─────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 75)
    print("RESEARCH EVALUATION — PUBLIC SERVICE AI PIPELINE")
    print("Comparing 4 models for retrieval + intent classification")
    print("=" * 75 + "\n")

    schemes = load_schemes()
    print(f"Loaded {len(schemes)} schemes from metadata.\n")

    retrieval_results = []
    intent_results    = []

    # ── MODEL 1: TF-IDF ──────────────────────────────────
    print("── Model 1: TF-IDF + Cosine Similarity ──")
    m1 = TFIDFRetriever(schemes)
    retrieval_results.append(evaluate_retrieval(lambda q: m1.search(q, 5), "M1: TF-IDF + Cosine"))
    intent_results.append(evaluate_intent(tfidf_intent, "M1: Keyword Rules"))
    print("  Done.\n")

    # ── MODEL 2: BM25 + Zero-shot NLI ────────────────────
    print("── Model 2: BM25 + Zero-shot NLI ──")
    m2_retriever = BM25Retriever(schemes)
    m2_intent    = load_zeroshot_intent()
    retrieval_results.append(evaluate_retrieval(lambda q: m2_retriever.search(q, 5), "M2: BM25"))
    intent_results.append(evaluate_intent(m2_intent, "M2: Zero-shot NLI"))
    print("  Done.\n")

    # ── MODEL 3: SBERT + FAISS (no rule engine) ───────────
    print("── Model 3: SBERT + FAISS (no re-ranking) ──")
    m3_search = load_sbert_faiss(schemes)
    m3_intent = load_finetuned_intent()
    retrieval_results.append(evaluate_retrieval(lambda q: m3_search(q, 5), "M3: SBERT + FAISS"))
    intent_results.append(evaluate_intent(m3_intent, "M3: Fine-tuned DistilBERT"))
    print("  Done.\n")

    # ── MODEL 4: Full Pipeline ─────────────────────────────
    print("── Model 4: Full Pipeline (SBERT + FAISS + RuleEngine + DistilBERT) ──")
    m4_search, m4_intent = load_full_pipeline()
    retrieval_results.append(evaluate_retrieval(lambda q: m4_search(q, 5), "M4: Full Pipeline (Ours)"))
    intent_results.append(evaluate_intent(m4_intent, "M4: DistilBERT + Keyword Prior"))
    print("  Done.\n")

    # ── PRINT RESULTS ──────────────────────────────────────
    print_retrieval_table(retrieval_results)
    print_intent_table(intent_results)

    # ── IMPROVEMENT SUMMARY ────────────────────────────────
    print("\n" + "=" * 75)
    print("IMPROVEMENT SUMMARY (M4 vs M1 baseline)")
    print("=" * 75)
    m1r = retrieval_results[0]
    m4r = retrieval_results[3]
    m1i = intent_results[0]
    m4i = intent_results[3]

    print(f"  Recall@1  : {m1r['recall@1']:.1%} → {m4r['recall@1']:.1%}  "
          f"(+{(m4r['recall@1']-m1r['recall@1'])*100:.1f}pp)")
    print(f"  Recall@5  : {m1r['recall@5']:.1%} → {m4r['recall@5']:.1%}  "
          f"(+{(m4r['recall@5']-m1r['recall@5'])*100:.1f}pp)")
    print(f"  MRR       : {m1r['mrr']:.3f} → {m4r['mrr']:.3f}  "
          f"(+{(m4r['mrr']-m1r['mrr']):.3f})")
    print(f"  Intent Acc: {m1i['accuracy']:.1%} → {m4i['accuracy']:.1%}  "
          f"(+{(m4i['accuracy']-m1i['accuracy'])*100:.1f}pp)")
    print("=" * 75)

    # ── SAVE JSON ──────────────────────────────────────────
    output = {
        "retrieval" : retrieval_results,
        "intent"    : intent_results,
    }
    out_path = Path(__file__).parent / "research_results.json"
    out_path.write_text(json.dumps(output, indent=2))
    print(f"\n✓ Results saved → {out_path}")
    print("  Use these numbers directly in your research paper.\n")


if __name__ == "__main__":
    main()