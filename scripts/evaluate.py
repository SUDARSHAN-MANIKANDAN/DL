

import sys
import json
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.retriever import DenseRetriever, RuleEngine
from src.nlp       import IntentClassifier, ProfileExtractor


INTENT_EVAL = [
    ("What farming subsidy can I get in Bihar?",                     "scheme"),
    ("My PM-Kisan payment is pending for 3 months.",                 "grievance"),
    ("I need a scholarship and also want to report my college.",      "both"),
    ("Hello, who are you?",                                           "general"),
    ("I am SC student looking for scholarship in Tamil Nadu",         "scheme"),
    ("The ration shop is cheating us.",                               "grievance"),
    ("Looking for health scheme for pregnant women",                  "scheme"),
    ("My pension has not arrived. I want to complain too.",           "both"),
    ("What is the government?",                                       "general"),
    ("I am unemployed youth from Rajasthan, 22 years old OBC.",       "scheme"),
    ("The hospital refused to accept my Ayushman card.",              "grievance"),
    ("Need skill training and housing scheme for daily wage worker.", "scheme"),
]

RETRIEVAL_EVAL = [
    
    ("PM Kisan farmer income support",                 "PM-Kisan"),
    ("scholarship for SC students higher education",   "scholarship"),
    ("health insurance for poor families",             "Ayushman"),
    ("skill development training unemployed youth",    "skill"),
    ("housing scheme for economically weaker section", "housing"),
    ("maternity benefit scheme for pregnant women",    "maternity"),
]


def evaluate_intent():
    print("=" * 50)
    print("INTENT CLASSIFIER EVALUATION")
    print("=" * 50)
    clf = IntentClassifier()
    correct = 0
    for query, expected in INTENT_EVAL:
        result = clf.predict(query)
        match  = result.intent == expected
        correct += int(match)
        status = "✓" if match else "✗"
        print(f"  {status}  [{expected:10s}] predicted=[{result.intent:10s}] conf={result.confidence:.2f}  '{query[:50]}'")
    acc = correct / len(INTENT_EVAL)
    print(f"\nAccuracy: {correct}/{len(INTENT_EVAL)} = {acc:.1%}\n")
    return acc


def evaluate_retrieval():
    print("=" * 50)
    print("RETRIEVAL EVALUATION (keyword-in-top-5)")
    print("=" * 50)
    retriever = DenseRetriever()
    hits_at = {1: 0, 3: 0, 5: 0}
    mrr_total = 0.0

    for query, keyword in RETRIEVAL_EVAL:
        results = retriever.search(query, top_k=5)
        names = [r.get("name", "").lower() for r in results]
        kw    = keyword.lower()

        # Check hits@k
        for k in [1, 3, 5]:
            if any(kw in n for n in names[:k]):
                hits_at[k] += 1

        # MRR
        for rank, name in enumerate(names, 1):
            if kw in name:
                mrr_total += 1.0 / rank
                break

        found = "✓" if any(kw in n for n in names) else "✗"
        print(f"  {found}  [{keyword:15s}]  top-5: {[n[:30] for n in names[:3]]}")

    n = len(RETRIEVAL_EVAL)
    print(f"\nRecall@1={hits_at[1]/n:.1%}  @3={hits_at[3]/n:.1%}  @5={hits_at[5]/n:.1%}  MRR={mrr_total/n:.3f}\n")
    return hits_at, mrr_total / n


def evaluate_latency():
    print("=" * 50)
    print("LATENCY TEST (pipeline end-to-end)")
    print("=" * 50)
    from src.pipeline import PublicServicePipeline
    pipe  = PublicServicePipeline.get()
    query = "I am a 35 year old SC farmer from Bihar. What schemes can I get?"

    times = []
    for i in range(3):
        t0 = time.time()
        pipe.run(query)
        elapsed = time.time() - t0
        times.append(elapsed)
        print(f"  Run {i+1}: {elapsed:.2f}s")

    avg = sum(times) / len(times)
    print(f"\nAverage latency: {avg:.2f}s\n")


if __name__ == "__main__":
    evaluate_intent()
    evaluate_retrieval()
    evaluate_latency()
