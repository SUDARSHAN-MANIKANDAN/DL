
import json
import pickle
import numpy as np
from pathlib import Path
from tqdm import tqdm

import faiss
from sentence_transformers import SentenceTransformer

DATA_DIR   = Path(__file__).parent.parent / "data"
MODELS_DIR = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

MODEL_NAME  = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_PATH  = MODELS_DIR / "schemes.index"
META_PATH   = MODELS_DIR / "schemes_meta.pkl"


def build_text(scheme: dict) -> str:
    """
    Combine all scheme fields into a single rich string for embedding.
    Weighting: name repeated 3x (most important), then description, tags, sector.
    This is a simple form of importance-weighted field concatenation.
    """
    parts = [
        scheme.get("name", ""),
        scheme.get("name", ""),        # repeat for weight
        scheme.get("name", ""),
        scheme.get("description", ""),
        scheme.get("sector", ""),
        scheme.get("ministry", ""),
        scheme.get("tags", ""),
        scheme.get("level", ""),
    ]
    return " ".join(p for p in parts if p).strip()


def build_index():
    # Load schemes
    raw_path = DATA_DIR / "schemes_raw.json"
    if not raw_path.exists():
        raise FileNotFoundError(
            "schemes_raw.json not found. Run scripts/scrape_schemes.py first."
        )

    schemes = json.loads(raw_path.read_text(encoding="utf-8"))
    print(f"Loaded {len(schemes)} schemes")

    # Load encoder
    print(f"Loading encoder: {MODEL_NAME}  (downloads ~50MB first time)")
    model = SentenceTransformer(MODEL_NAME)

    # Build text corpus
    texts = [build_text(s) for s in schemes]

    # Encode in batches (batch_size=64 is fine on 8GB RAM)
    print("Encoding schemes...")
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,   # L2-normalise → inner product = cosine
        convert_to_numpy=True,
    )
    embeddings = embeddings.astype(np.float32)
    print(f"Embeddings shape: {embeddings.shape}")  # (N, 384)

    # Build FAISS index
    # IndexFlatIP = exact inner-product search (cosine since normalised)
    # For 4000 schemes, exact search is fast enough (~2ms per query)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    print(f"FAISS index built: {index.ntotal} vectors")

    # Save index
    faiss.write_index(index, str(INDEX_PATH))
    print(f"✓ Index saved → {INDEX_PATH}")

    # Save metadata (scheme dicts, needed to return results)
    with open(META_PATH, "wb") as f:
        pickle.dump(schemes, f)
    print(f"✓ Metadata saved → {META_PATH}")

    print("\nDone! Index is ready for retrieval.")


if __name__ == "__main__":
    build_index()
