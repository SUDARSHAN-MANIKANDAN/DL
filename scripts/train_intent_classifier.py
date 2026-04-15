
import json
import random
import pickle
from pathlib import Path

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from tqdm import tqdm

MODELS_DIR = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

INTENT_LABELS  = ["scheme", "grievance", "both", "general"]
LABEL2ID       = {l: i for i, l in enumerate(INTENT_LABELS)}
ID2LABEL       = {i: l for l, i in LABEL2ID.items()}



TEMPLATES = {
    "scheme": [
        "I am a {age} year old {occ} from {state}. What schemes can I get?",
        "What government benefits are available for {occ} in {state}?",
        "I belong to {caste} category, income is {income}. Which yojanas apply to me?",
        "My wife is pregnant. Are there any schemes for {caste} women?",
        "I need financial help. I am {age} years old {occ}.",
        "Tell me about scholarship schemes for {caste} students in {state}.",
        "What subsidies does the government give for {occ}?",
        "I am a {age} year old widow from {state}. Help me find welfare schemes.",
        "Looking for health insurance scheme for BPL family in {state}.",
        "Is there any housing scheme for {caste} community people?",
    ],
    "grievance": [
        "My {scheme} payment has not arrived for {months} months.",
        "I submitted my application {months} months ago but got no response.",
        "The officer asked for a bribe at the {dept} office.",
        "My ration card is not working at the PDS shop.",
        "I have not received my pension for {months} months.",
        "The {dept} department is not addressing my complaint.",
        "My scholarship amount was deducted without reason.",
        "How do I file a complaint against the electricity department?",
        "Road in our village has not been repaired for {months} months despite complaints.",
        "Hospital refused to treat me under Ayushman Bharat.",
    ],
    "both": [
        "I want to apply for PM-Kisan but my previous payment is also pending.",
        "How do I apply for a scheme and also complain about delayed benefits?",
        "I am eligible for housing scheme but my application is stuck.",
        "Tell me about health schemes and also how to complain about hospital.",
        "I need skill development scheme and also want to report corruption.",
    ],
    "general": [
        "Hello, can you help me?",
        "What is the government?",
        "How are you?",
        "What documents do I need?",
        "Tell me about India.",
        "Who is the Prime Minister?",
        "Thank you for the help!",
        "I want to know more.",
        "Can you explain this simply?",
        "What is Aadhaar card?",
    ],
}

FILL_VARS = {
    "age"    : ["25", "35", "45", "55", "22", "40", "60"],
    "occ"    : ["farmer", "student", "daily wage worker", "widow", "disabled person", "artisan"],
    "state"  : ["Bihar", "Rajasthan", "Maharashtra", "Tamil Nadu", "Odisha", "UP"],
    "caste"  : ["SC", "ST", "OBC", "EWS", "minority"],
    "income" : ["1 lakh", "50000", "2 lakhs", "80000"],
    "scheme" : ["PM-Kisan", "pension", "scholarship", "MGNREGA"],
    "months" : ["2", "3", "6", "4"],
    "dept"   : ["revenue", "agriculture", "education", "health"],
}


def generate_dataset(n_per_class=1500) -> list[dict]:
    data = []
    for label, templates in TEMPLATES.items():
        count = 0
        while count < n_per_class:
            template = random.choice(templates)
            try:
                filled = template.format(
                    **{k: random.choice(v) for k, v in FILL_VARS.items()}
                )
            except KeyError:
                filled = template
            data.append({"text": filled, "label": LABEL2ID[label]})
            count += 1
    random.shuffle(data)
    return data



class IntentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.encodings = tokenizer(
            texts, truncation=True, padding=True, max_length=max_len
        )
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def train():
    print("Generating synthetic training data...")
    data   = generate_dataset(n_per_class=1500)
    texts  = [d["text"] for d in data]
    labels = [d["label"] for d in data]

    X_train, X_val, y_train, y_val = train_test_split(
        texts, labels, test_size=0.15, stratify=labels, random_state=42
    )
    print(f"Train: {len(X_train)}  Val: {len(X_val)}")

    # Tokeniser + Model
    model_name = "distilbert-base-uncased"
    print(f"Loading {model_name}...")
    tokenizer = DistilBertTokenizerFast.from_pretrained(model_name)
    model     = DistilBertForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(INTENT_LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    model.train()

   
    train_ds = IntentDataset(X_train, y_train, tokenizer)
    val_ds   = IntentDataset(X_val,   y_val,   tokenizer)
    train_dl = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_dl   = DataLoader(val_ds,   batch_size=64)


    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    total_steps = len(train_dl) * 3
    scheduler   = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=total_steps // 10, num_training_steps=total_steps
    )

    device = torch.device("cpu")  
    model.to(device)


    best_val_f1 = 0.0
    for epoch in range(3):
        model.train()
        total_loss = 0
        for batch in tqdm(train_dl, desc=f"Epoch {epoch+1}/3"):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss    = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_dl)
        print(f"Epoch {epoch+1} — avg loss: {avg_loss:.4f}")

    
        model.eval()
        all_preds, all_true = [], []
        with torch.no_grad():
            for batch in val_dl:
                batch = {k: v.to(device) for k, v in batch.items()}
                logits = model(**batch).logits
                preds  = torch.argmax(logits, dim=-1).cpu().numpy()
                all_preds.extend(preds)
                all_true.extend(batch["labels"].cpu().numpy())

        report = classification_report(
            all_true, all_preds,
            target_names=INTENT_LABELS, output_dict=True
        )
        val_f1 = report["macro avg"]["f1-score"]
        print(f"  Val macro-F1: {val_f1:.4f}")
        print(classification_report(all_true, all_preds, target_names=INTENT_LABELS))

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            save_path   = MODELS_DIR / "intent_classifier"
            model.save_pretrained(str(save_path))
            tokenizer.save_pretrained(str(save_path))
            print(f"  ✓ Best model saved → {save_path}")

    print(f"\nTraining complete! Best val F1: {best_val_f1:.4f}")
    print("To use fine-tuned model, update IntentClassifier in src/nlp.py")


if __name__ == "__main__":
    train()
