"""Run ONCE on your laptop or Google Colab to create embeddings.npz.

    pip install sentence-transformers
    python precompute_embeddings.py

Then commit embeddings.npz with the code. The deployed server reads the saved
MiniLM vectors with plain numpy, so it needs no PyTorch, starts in seconds and
fits free hosting plans (256 to 512 MB RAM).
"""

from __future__ import annotations

import re

import numpy as np
from sentence_transformers import SentenceTransformer

from data import TOPIC_TAGS, TOPICS, generate_dataset
from engine import EMBEDDINGS_FILE, MODEL_NAME, _STOPWORDS

# Extra interest words a judge might type when creating a user.
EXTRA_INTERESTS = [
    "sports", "football", "movies", "anime", "photography", "art", "design", "science",
    "space", "cars", "fashion", "books", "education", "health", "news", "comedy",
    "pakistan", "startups", "business", "programming", "web development", "data science",
    "machine learning", "street food", "video games", "hiking", "investing", "pop music",
]


def main() -> None:
    posts, _ = generate_dataset(seed=42)
    model = SentenceTransformer(MODEL_NAME)

    # Must match the text format used by engine.py for live encoding.
    post_texts = [f"{p['title']} {' '.join(p['tags'])}" for p in posts]
    post_vectors = model.encode(post_texts, normalize_embeddings=True, show_progress_bar=True)

    keys: set[str] = set(TOPICS)
    for tags in TOPIC_TAGS.values():
        keys.update(tags)
    for p in posts:
        keys.update(t.lower() for t in p["tags"])
        keys.update(
            tok for tok in re.findall(r"[a-z0-9]+", p["title"].lower())
            if len(tok) > 2 and tok not in _STOPWORDS and not tok.isdigit()
        )
    keys.update(EXTRA_INTERESTS)
    tag_keys = sorted(keys)
    tag_vectors = model.encode(tag_keys, normalize_embeddings=True, show_progress_bar=True)

    np.savez_compressed(
        EMBEDDINGS_FILE,
        post_ids=np.array([p["id"] for p in posts]),
        post_vectors=np.asarray(post_vectors, dtype=np.float32),
        tag_keys=np.array(tag_keys),
        tag_vectors=np.asarray(tag_vectors, dtype=np.float32),
    )
    size_kb = EMBEDDINGS_FILE.stat().st_size // 1024
    print(f"Saved {len(posts)} post vectors and {len(tag_keys)} tag vectors to {EMBEDDINGS_FILE.name} ({size_kb} KB)")


if __name__ == "__main__":
    main()
