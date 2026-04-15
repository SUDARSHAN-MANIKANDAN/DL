import json
import matplotlib.pyplot as plt


with open("research_results.json", "r") as f:
    data = json.load(f)

retrieval = data["retrieval"]

models = [m["model"] for m in retrieval]
recall1 = [m["recall@1"] for m in retrieval]
recall3 = [m["recall@3"] for m in retrieval]
recall5 = [m["recall@5"] for m in retrieval]
mrr     = [m["mrr"] for m in retrieval]
latency = [m["avg_latency"] for m in retrieval]


colors = ['#4C72B0', '#55A868', '#C44E52', '#8172B2']


plt.figure(figsize=(8,5))

for i in range(len(models)):
    plt.plot([1, 3, 5],
             [recall1[i], recall3[i], recall5[i]],
             marker='o',
             linewidth=2,
             color=colors[i],
             label=models[i])

plt.xlabel("K", fontsize=12)
plt.ylabel("Recall@K", fontsize=12)
plt.title("Recall@K Comparison", fontsize=14)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("recall_k.png", dpi=300)
plt.show()



plt.figure(figsize=(8,5))

plt.bar(models, mrr, color=colors)

plt.xlabel("Models", fontsize=12)
plt.ylabel("MRR", fontsize=12)
plt.title("MRR Comparison", fontsize=14)
plt.xticks(rotation=5)
plt.tight_layout()
plt.savefig("mrr.png", dpi=300)
plt.show()



plt.figure(figsize=(8,5))

plt.bar(models, latency, color=colors)

plt.xlabel("Models", fontsize=12)
plt.ylabel("Latency (seconds)", fontsize=12)
plt.title("Latency Comparison", fontsize=14)
plt.xticks(rotation=5)
plt.tight_layout()
plt.savefig("latency.png", dpi=300)
plt.show()




plt.figure(figsize=(7,5))

for i in range(len(models)):
    plt.scatter(latency[i], recall5[i],
                s=120,
                color=colors[i])

    plt.annotate(
        models[i],
        (latency[i], recall5[i]),
        textcoords="offset points",
        xytext=(-5, -10),   
        ha='left',
        fontsize=9
    )

# Add margins so text stays inside
plt.xlim(min(latency) - 0.005, max(latency) + 0.005)
plt.ylim(min(recall5) - 0.05, max(recall5) + 0.05)

plt.xlabel("Latency (seconds)", fontsize=12)
plt.ylabel("Recall@5", fontsize=12)
plt.title("Recall vs Latency Trade-off", fontsize=14)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("tradeoff.png", dpi=300)
plt.show()


# -------------------------------
# 5. Combined Score
# -------------------------------
score = [(recall5[i] + mrr[i]) / latency[i] for i in range(len(models))]

plt.figure(figsize=(8,5))

plt.bar(models, score, color=colors)

plt.xlabel("Models", fontsize=12)
plt.ylabel("Combined Score", fontsize=12)
plt.title("Overall Performance Comparison", fontsize=14)
plt.xticks(rotation=5)
plt.tight_layout()
plt.savefig("overall.png", dpi=300)
plt.show()