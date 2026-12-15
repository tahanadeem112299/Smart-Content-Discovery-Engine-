"""Personalised hybrid recommendation engine for NEXATHON 2026."""

from __future__ import annotations

from collections import Counter, deque
from datetime import datetime, timezone
import difflib
import math
import os
from pathlib import Path
import random
import re
import threading
import time
from typing import Any

import numpy as np

from data import REFERENCE_NOW, TOPIC_TAGS, TOPICS, generate_dataset, random_new_post

MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDINGS_FILE = Path(__file__).resolve().parent / "embeddings.npz"

_model_lock = threading.Lock()
_model_cache: dict[str, Any] = {}
_precomputed_cache: dict[str, Any] = {}


def load_model() -> Any:
    """Load the MiniLM model once per process; return None if unavailable.

    Set NEXATHON_LIVE_MODEL=0 to never load it (light deployments).
    """
    with _model_lock:
        if "model" in _model_cache:
            return _model_cache["model"]
        model = None
        if os.environ.get("NEXATHON_LIVE_MODEL", "1") != "0":
            try:
                from sentence_transformers import SentenceTransformer

                model = SentenceTransformer(MODEL_NAME)
            except Exception:
                model = None
        _model_cache["model"] = model
        return model


def load_precomputed() -> dict[str, Any] | None:
    """Load embeddings.npz (made by precompute_embeddings.py) once; None if missing or broken."""
    with _model_lock:
        if "data" in _precomputed_cache:
            return _precomputed_cache["data"]
        data = None
        if EMBEDDINGS_FILE.is_file():
            try:
                with np.load(EMBEDDINGS_FILE, allow_pickle=False) as npz:
                    data = {
                        "post_ids": [str(x) for x in npz["post_ids"]],
                        "post_vectors": np.asarray(npz["post_vectors"], dtype=np.float32),
                        "tag_keys": [str(x) for x in npz["tag_keys"]],
                        "tag_vectors": np.asarray(npz["tag_vectors"], dtype=np.float32),
                    }
                data["tag_index"] = {k: i for i, k in enumerate(data["tag_keys"])}
            except Exception:
                data = None
        _precomputed_cache["data"] = data
        return data


ALLOWED_ACTIONS = ("like", "skip", "view", "share", "save")
# How much each action says about interest in a post (also its weight for auto trending).
ACTION_WEIGHT = {"view": 0.2, "like": 1.0, "save": 1.5, "share": 2.0, "skip": 0.0}
TREND_WINDOW_SECONDS = 30 * 60
TREND_MIN_SCORE = 4.0
TREND_MAX_TAGS = 3
USER_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.@:\-]{1,64}$")
MAX_INTERESTS = 25

# Everyday words a judge may type, mapped to tags the platform knows.
# Used when a word has no vector of its own (typos are handled separately).
INTEREST_SYNONYMS: dict[str, list[str]] = {
    "sport": ["sports"], "sports": ["sports"], "football": ["sports"], "soccer": ["sports"],
    "hockey": ["sports"], "tennis": ["sports"], "athletics": ["sports", "running"],
    "babar": ["cricket"], "pcb": ["cricket"], "wicket": ["cricket"], "odi": ["cricket"],
    "technology": ["tech"], "programming": ["coding", "software"], "programmer": ["coding"],
    "developer": ["coding", "software"], "development": ["software"], "computer": ["tech"],
    "computers": ["tech"], "artificial intelligence": ["ai"], "machine learning": ["ml", "ai"],
    "data science": ["ml", "python"], "deep learning": ["ml", "ai"], "llm": ["ai"], "chatgpt": ["ai"],
    "web": ["software", "coding"], "javascript": ["coding"], "java": ["coding"], "devops": ["cloud"],
    "aws": ["cloud"], "startup": ["tech", "fintech"], "startups": ["tech", "fintech"],
    "games": ["gaming"], "game": ["gaming"], "gamer": ["gaming"], "video games": ["gaming"],
    "videogames": ["gaming"], "pubg": ["gaming", "fps"], "fortnite": ["gaming", "fps"],
    "minecraft": ["gaming"], "playstation": ["gaming"], "xbox": ["gaming"], "console": ["gaming"],
    "cook": ["cooking"], "cuisine": ["food"], "foodie": ["food"], "eating": ["food"],
    "restaurants": ["food", "streetfood"], "restaurant": ["food", "streetfood"],
    "street food": ["streetfood"], "baking": ["baking"], "dessert": ["baking"], "tea": ["coffee"],
    "chai": ["coffee"], "trip": ["travel"], "trips": ["travel"], "traveling": ["travel"],
    "travelling": ["travel"], "tourist": ["tourism"], "hiking": ["mountains", "adventure"],
    "trekking": ["mountains", "adventure"], "camping": ["adventure", "mountains"],
    "nature": ["mountains", "adventure"], "beach": ["beaches"], "holiday": ["travel", "beaches"],
    "gym": ["gym"], "exercise": ["workout"], "health": ["fitness", "nutrition"],
    "healthy": ["nutrition"], "diet": ["nutrition"], "yoga": ["fitness"], "bodybuilding": ["strength", "gym"],
    "weightlifting": ["strength"], "running": ["running"], "jogging": ["running"],
    "songs": ["music"], "song": ["music"], "singing": ["music"], "rap": ["hiphop"],
    "hip hop": ["hiphop"], "edm": ["music"], "pop": ["music"], "rock": ["indie"], "band": ["concerts"],
    "money": ["finance"], "investment": ["investing"], "invest": ["investing"],
    "trading": ["stocks", "markets"], "trader": ["stocks"], "stock market": ["stocks", "markets"],
    "bitcoin": ["crypto"], "ethereum": ["crypto"], "blockchain": ["crypto"], "web3": ["crypto"],
    "economy": ["markets", "finance"], "banking": ["finance", "fintech"], "saving": ["budgeting"],
    "savings": ["budgeting"], "business": ["finance", "markets"], "freelancing": ["finance"],
}


def _char_trigrams(text: str) -> set[str]:
    padded = f"  {text} "
    return {padded[i:i + 3] for i in range(len(padded) - 2)}


def parse_interests(raw: Any) -> dict[str, float]:
    """Accept interests in any common shape and return {tag: weight in [0, 1]}.

    Accepted: {"cricket": 0.9}, ["cricket", "ai"], "cricket, ai", [{"tag": "ai", "weight": 0.5}], None.
    """
    pairs: list[tuple[str, Any]] = []
    if raw is None:
        return {}
    if isinstance(raw, str):
        pairs = [(part, 1.0) for part in re.split(r"[,;|\n]+", raw)]
    elif isinstance(raw, dict):
        pairs = list(raw.items())
    elif isinstance(raw, (list, tuple)):
        for item in raw:
            if isinstance(item, dict):
                pairs.append((item.get("tag") or item.get("name") or "", item.get("weight", 1.0)))
            else:
                pairs.append((item, 1.0))
    else:
        raise EngineBadRequestError("interests must be an object, a list or a comma-separated string")

    out: dict[str, float] = {}
    for key, weight in pairs:
        tag = re.sub(r"\s+", " ", str(key).strip().lower().lstrip("#")).strip()
        if not tag or len(tag) > 40:
            continue
        try:
            w = float(weight)
        except (TypeError, ValueError):
            w = 1.0
        if not math.isfinite(w):
            w = 1.0
        out[tag] = max(0.0, min(1.0, w))
        if len(out) >= MAX_INTERESTS:
            break
    return out
DEFAULT_WEIGHTS: dict[str, float] = {
    "interest": 0.50,
    "recency": 0.20,
    "popularity": 0.15,
    "trending": 0.15,
}
_STOPWORDS = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "by",
    "for",
    "from",
    "in",
    "into",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "vs",
    "with",
}


class EngineNotFoundError(Exception):
    """Raised when a requested user or post does not exist."""


class EngineConflictError(Exception):
    """Raised when creating a user whose ID already exists."""


class EngineBadRequestError(Exception):
    """Raised on invalid engine inputs or arguments."""


def _normalize_vec(vec: np.ndarray) -> np.ndarray:
    """Return L2-normalized float32 vector, or zero vector if norm is negligible."""
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32)


def _tokenize(text: str) -> list[str]:
    """Extract lowercase alphanumeric tokens."""
    return [tok for tok in re.findall(r"[a-z0-9]+", text.lower()) if tok and tok not in _STOPWORDS]


def _char_ngrams(token: str, n: int = 4) -> list[str]:
    """Extract character n-grams for morphological matching on unknown tags."""
    if len(token) < n:
        return []
    return [f"__c{n}_{token[i:i + n]}" for i in range(len(token) - n + 1)]


class RecommendationEngine:
    """Thread-safe hybrid recommendation engine with embeddings or tag-vector fallback."""

    def __init__(
        self,
        force_tag_mode: bool = False,
        seed: int = 42,
        weights: dict[str, float] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.force_tag_mode = bool(force_tag_mode)
        self.seed = int(seed)
        self.weights: dict[str, float] = {}
        self.set_weights(weights if weights is not None else dict(DEFAULT_WEIGHTS))

        # Vector source, in order of preference:
        #   1. precomputed MiniLM vectors (embeddings.npz): ML quality, no torch at runtime
        #   2. live MiniLM model (loaded once per process and shared)
        #   3. tag + token vectors (always works)
        self._model: Any = None
        self._precomputed: dict[str, Any] | None = None
        self.mode: str = "tags"
        self.embedding_source: str = "tags"
        if not self.force_tag_mode:
            self._precomputed = load_precomputed()
            if self._precomputed is not None:
                self.mode = "embeddings"
                self.embedding_source = "precomputed"
            else:
                self._model = load_model()
                if self._model is not None:
                    self.mode = "embeddings"
                    self.embedding_source = "live-model"

        self._tag_embed_cache: dict[str, np.ndarray] = {}
        self._term_match: dict[str, str] = {}
        self._known_cache: set[str] = set()
        self._known_sig: int = -1
        self._vocab: dict[str, int] = {}
        self._dim: int = 0

        self.posts: list[dict] = []
        self.posts_by_id: dict[str, dict] = {}
        self._post_idx_by_id: dict[str, int] = {}
        self._post_matrix: np.ndarray = np.zeros((0, 1), dtype=np.float32)
        self._post_recency: np.ndarray = np.zeros(0, dtype=np.float32)
        self._post_popularity: np.ndarray = np.zeros(0, dtype=np.float32)
        self._post_topics: list[str] = []
        self._post_tags_lower: list[list[str]] = []

        self.users: dict[str, dict] = {}
        # Manual override list (optional, API only). Real trending is computed from activity.
        self.trending_tags: list[str] = []
        self.trending_set: set[str] = set()
        self.auto_trending: bool = True
        self._events: deque = deque(maxlen=2000)
        self._sim_rng = random.Random()

        self._init_data_and_vectors(rebuild_post_vectors=True)

    def _init_data_and_vectors(self, rebuild_post_vectors: bool = False) -> None:
        """Load seeded posts/users and optionally precompute post vectors."""
        raw_posts, raw_users = generate_dataset(seed=self.seed)

        if not rebuild_post_vectors and len(self.posts) == len(raw_posts):
            fresh = {p["id"]: p for p in raw_posts}
            for p in self.posts:
                src = fresh.get(p["id"])
                if src:
                    for k in ("likes", "shares", "saves", "views"):
                        p[k] = src.get(k, 0)
            self._precompute_post_signals()
        if hasattr(self, "_events"):
            self._events.clear()

        if rebuild_post_vectors or len(self.posts) != len(raw_posts):
            self.posts = raw_posts
            self.posts_by_id = {p["id"]: p for p in self.posts}
            self._post_idx_by_id = {p["id"]: idx for idx, p in enumerate(self.posts)}
            self._post_topics = [p["tags"][0].lower() for p in self.posts]
            self._post_tags_lower = [[t.lower() for t in p["tags"]] for p in self.posts]
            self._precompute_post_signals()
            self._precompute_post_vectors()

        self.trending_tags = []
        self.trending_set = set()
        self.users = {}
        for uid, u in raw_users.items():
            user_obj = {
                "id": uid,
                "name": u["name"],
                "interests": {k.lower(): float(v) for k, v in u["interests"].items()},
                "declared_interests": {k.lower(): float(v) for k, v in u["declared_interests"].items()},
                "true_interests": dict(u["true_interests"]),
                "simulated_likes": list(u["simulated_likes"]),
                "train_likes": list(u["train_likes"]),
                "test_likes": list(u["test_likes"]),
                "liked": set(),
                "skipped": set(),
                "seen": set(),
                "behavior_vec": None,
                "vec": None,
                "recent_activity": [],
                "latest_change": "Seeded profile ready" if u["interests"] else "New cold-start user",
                "_last_topic_streak": ("", 0),
            }
            self._recompute_user_vec(user_obj)
            self.users[uid] = user_obj

    @staticmethod
    def _engagement(p: dict) -> float:
        return (
            float(p.get("likes", 0))
            + 2.0 * float(p.get("shares", 0))
            + 1.5 * float(p.get("saves", 0))
            + 0.05 * float(p.get("views", 0))
        )

    def _precompute_post_signals(self) -> None:
        """Recency from post age; popularity from live engagement (likes, shares, saves, views)."""
        recencies: list[float] = []
        for p in self.posts:
            dt = datetime.fromisoformat(p["created_at"].replace("Z", "+00:00"))
            age_hours = max(0.0, (REFERENCE_NOW - dt).total_seconds() / 3600.0)
            recencies.append(math.exp(-age_hours / 72.0))
        self._post_recency = np.asarray(recencies, dtype=np.float32)
        self._refresh_popularity()

    def _refresh_popularity(self) -> None:
        eng = [self._engagement(p) for p in self.posts]
        denom = math.log1p(max(eng, default=1.0)) or 1.0
        pops = [math.log1p(e) / denom for e in eng]
        # A brand-new post keeps its fair-start prior until real engagement overtakes it.
        for i, p in enumerate(self.posts):
            prior = p.get("_popularity_prior")
            if prior is not None:
                pops[i] = max(pops[i], float(prior))
        self._post_popularity = np.asarray(pops, dtype=np.float32)

    def _precompute_post_vectors(self) -> None:
        """Precompute L2-normalized post vectors using MiniLM or tag+token fallback."""
        if self.mode == "embeddings" and self._precomputed is not None:
            pre = self._precomputed
            row_of = {pid: i for i, pid in enumerate(pre["post_ids"])}
            if all(p["id"] in row_of for p in self.posts):
                mat = pre["post_vectors"][[row_of[p["id"]] for p in self.posts]]
                self._post_matrix = np.asarray(
                    [_normalize_vec(v) for v in mat], dtype=np.float32
                ).reshape(len(self.posts), -1)
                self._dim = int(self._post_matrix.shape[1])
                return
            # Dataset no longer matches the saved file: fall back safely instead of crashing.
            self._precomputed = None
            self._model = load_model() if not self.force_tag_mode else None
            if self._model is not None:
                self.embedding_source = "live-model"
            else:
                self.mode = "tags"
                self.embedding_source = "tags"

        if self.mode == "embeddings" and self._model is not None:
            texts = [f"{p['title']} {' '.join(p['tags'])}" for p in self.posts]
            mat = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            self._post_matrix = np.asarray(mat, dtype=np.float32)
            self._dim = int(self._post_matrix.shape[1])
            return

        # Tag + title-token + char-4gram vocabulary for fast deterministic semantic fallback.
        vocab: dict[str, int] = {}

        def add_feature(feat: str) -> None:
            if feat not in vocab:
                vocab[feat] = len(vocab)

        for p in self.posts:
            for tag in p["tags"]:
                for tok in _tokenize(tag):
                    add_feature(tok)
                    for cg in _char_ngrams(tok, 4):
                        add_feature(cg)
            for tok in _tokenize(p["title"]):
                add_feature(tok)
                for cg in _char_ngrams(tok, 4):
                    add_feature(cg)

        self._vocab = vocab
        self._dim = max(1, len(vocab))
        mat = np.zeros((len(self.posts), self._dim), dtype=np.float32)

        for row_idx, p in enumerate(self.posts):
            vec = np.zeros(self._dim, dtype=np.float32)
            for tag_idx, tag in enumerate(p["tags"]):
                tag_w = 2.2 if tag_idx == 0 else 1.4
                for tok in _tokenize(tag):
                    vec[vocab[tok]] += tag_w
                    for cg in _char_ngrams(tok, 4):
                        vec[vocab[cg]] += tag_w * 0.15
            for tok in _tokenize(p["title"]):
                vec[vocab[tok]] += 0.8
                for cg in _char_ngrams(tok, 4):
                    vec[vocab[cg]] += 0.8 * 0.15
            mat[row_idx] = _normalize_vec(vec)

        self._post_matrix = mat

    def _known_terms(self) -> set[str]:
        """Tags (and topic names) present on posts: the words the platform knows for sure."""
        if self._known_sig != len(self._post_tags_lower):
            terms: set[str] = set()
            for tags in self._post_tags_lower:
                terms.update(tags)
            self._known_cache = terms
            self._known_sig = len(self._post_tags_lower)
        return self._known_cache

    def _all_topics(self) -> list[str]:
        """Main topics present in the catalogue (not limited to the 8 seed topics)."""
        return sorted(set(self._post_topics))

    def _vectorize_tag_query(self, text: str) -> np.ndarray:
        """Turn any interest word into a vector, even if the platform has never seen it.

        Order: known tag -> synonym map -> the word's own meaning (embeddings) -> closest
        spelling of a known tag (typos such as "crikcet"). The route taken is kept in
        self._term_match for transparency (shown on the user profile).
        """
        key = re.sub(r"\s+", " ", text.strip().lower().lstrip("#")).strip()
        if not key:
            return np.zeros(self._dim, dtype=np.float32)
        if key in self._tag_embed_cache:
            return self._tag_embed_cache[key]

        known = self._known_terms()
        live_model = self.mode == "embeddings" and self._model is not None and self._precomputed is None
        vec = np.zeros(self._dim, dtype=np.float32)
        route = "unmatched"

        if key in known or live_model:
            vec = self._raw_term_vector(key)
            route = "known" if key in known else "semantic"
        if float(np.linalg.norm(vec)) < 1e-8 and key in INTEREST_SYNONYMS:
            mapped = [self._raw_term_vector(t) for t in INTEREST_SYNONYMS[key]]
            mapped = [m for m in mapped if float(np.linalg.norm(m)) > 1e-8]
            if mapped:
                vec = _normalize_vec(np.mean(mapped, axis=0))
                route = "synonym: " + ", ".join(INTEREST_SYNONYMS[key])
        best, best_sim = self._closest_spelling(key, known) if float(np.linalg.norm(vec)) < 1e-8 else (None, 0.0)
        if best is not None and best_sim >= 0.8:
            vec = self._raw_term_vector(best)
            route = f"spelling: {best}"
        if float(np.linalg.norm(vec)) < 1e-8 and self._has_own_meaning(key):
            vec = self._raw_term_vector(key)
            if float(np.linalg.norm(vec)) > 1e-8:
                route = "semantic"
        if float(np.linalg.norm(vec)) < 1e-8 and best is not None and best_sim >= 0.7:
            vec = self._raw_term_vector(best)
            route = f"spelling: {best}"

        self._term_match[key] = route
        self._tag_embed_cache[key] = vec
        return vec

    @staticmethod
    def _closest_spelling(key: str, known: set[str]) -> tuple[str | None, float]:
        """Closest known tag by spelling (catches typos like "crikcet" -> "cricket")."""
        if len(key) < 4:
            return None, 0.0
        best, best_sim = None, 0.0
        for term in sorted(known):
            if abs(len(term) - len(key)) > 3:
                continue
            sim = difflib.SequenceMatcher(None, key, term).ratio()
            if sim > best_sim:
                best, best_sim = term, sim
        return best, best_sim

    def _has_own_meaning(self, key: str) -> bool:
        """True when the active representation knows at least one whole word of the phrase."""
        if self.mode == "embeddings" and self._precomputed is not None:
            idx = self._precomputed["tag_index"]
            return key in idx or any(t in idx for t in _tokenize(key))
        if self.mode == "embeddings" and self._model is not None:
            return True
        return any(t in self._vocab for t in _tokenize(key))

    def _lexical_interests(self, user: dict) -> dict[str, float]:
        """User interest words resolved to catalogue tags (exact, synonym or spelling)."""
        out: dict[str, float] = {}
        for term, w in user["interests"].items():
            if w <= 0.0:
                continue
            key = re.sub(r"\s+", " ", term.strip().lower().lstrip("#")).strip()
            self._vectorize_tag_query(key)  # fills self._term_match
            route = self._term_match.get(key, "")
            targets = [key]
            if route.startswith("synonym: "):
                targets = [t.strip() for t in route[len("synonym: "):].split(",")]
            elif route.startswith("spelling: "):
                targets = [route[len("spelling: "):].strip()]
            for t in targets:
                out[t] = max(out.get(t, 0.0), float(w))
        return out

    def _raw_term_vector(self, key: str) -> np.ndarray:
        """Vector for a term from the active representation only (no synonym or typo help)."""
        key = key.strip().lower()
        if self.mode == "embeddings" and self._precomputed is not None:
            pre = self._precomputed
            if key in pre["tag_index"]:
                vec = _normalize_vec(pre["tag_vectors"][pre["tag_index"][key]])
            else:
                # Unknown phrase: average the known words inside it (e.g. "street food").
                hits = [pre["tag_vectors"][pre["tag_index"][t]] for t in _tokenize(key) if t in pre["tag_index"]]
                vec = _normalize_vec(np.mean(hits, axis=0)) if hits else np.zeros(self._dim, dtype=np.float32)
        elif self.mode == "embeddings" and self._model is not None:
            emb = self._model.encode([key], normalize_embeddings=True, show_progress_bar=False)[0]
            vec = _normalize_vec(np.asarray(emb, dtype=np.float32))
        else:
            vec = np.zeros(self._dim, dtype=np.float32)
            tokens = _tokenize(key)
            for tok in tokens:
                if tok in self._vocab:
                    vec[self._vocab[tok]] += 1.0
                for cg in _char_ngrams(tok, 4):
                    if cg in self._vocab:
                        vec[self._vocab[cg]] += 0.18
            vec = _normalize_vec(vec)
        return vec

    def _build_interest_vector(self, interests: dict[str, float]) -> np.ndarray:
        """Build L2-normalized vector from a map of tag weights."""
        if not interests:
            return np.zeros(self._dim, dtype=np.float32)

        acc = np.zeros(self._dim, dtype=np.float32)
        for tag, weight in interests.items():
            if weight <= 0.0:
                continue
            t_vec = self._vectorize_tag_query(tag)
            if float(np.linalg.norm(t_vec)) > 1e-8:
                acc += float(weight) * t_vec
        return _normalize_vec(acc)

    def _recompute_user_vec(self, user: dict) -> None:
        """Compose user vector from 0.4 * interest vector + 0.6 * liked/behaviour vector."""
        v_int = self._build_interest_vector(user["interests"])
        v_decl = self._build_interest_vector(user.get("declared_interests", {}))
        has_int = float(np.linalg.norm(v_int)) > 1e-8
        has_decl = float(np.linalg.norm(v_decl)) > 1e-8

        if has_int and has_decl:
            v_left = _normalize_vec(0.6 * v_int + 0.4 * v_decl)
        elif has_int:
            v_left = v_int
        else:
            v_left = v_decl

        liked_ids = [pid for pid in user["liked"] if pid in self._post_idx_by_id]
        if liked_ids:
            liked_mat = self._post_matrix[[self._post_idx_by_id[pid] for pid in liked_ids]]
            v_avg = _normalize_vec(np.mean(liked_mat, axis=0))
        else:
            v_avg = None

        v_ema = user["behavior_vec"]
        has_avg = v_avg is not None and float(np.linalg.norm(v_avg)) > 1e-8
        has_ema = v_ema is not None and float(np.linalg.norm(v_ema)) > 1e-8

        if has_avg and has_ema:
            v_right = _normalize_vec(0.5 * v_avg + 0.5 * v_ema)
        elif has_avg:
            v_right = v_avg
        elif has_ema:
            v_right = _normalize_vec(v_ema)
        else:
            v_right = None

        has_left = float(np.linalg.norm(v_left)) > 1e-8
        if has_left and v_right is not None:
            user["vec"] = _normalize_vec(0.4 * v_left + 0.6 * v_right)
        elif v_right is not None:
            user["vec"] = v_right
        elif has_left:
            user["vec"] = v_left
        else:
            user["vec"] = np.zeros(self._dim, dtype=np.float32)

    def set_weights(self, weights: dict[str, float]) -> None:
        """Set and normalize scoring formula weights."""
        with self._lock:
            required = ("interest", "recency", "popularity", "trending")
            parsed: dict[str, float] = {}
            for k in required:
                val = float(weights.get(k, DEFAULT_WEIGHTS[k]))
                if val < 0.0:
                    raise EngineBadRequestError(f"Weight '{k}' must be non-negative")
                parsed[k] = val
            total = sum(parsed.values())
            if total <= 0.0:
                raise EngineBadRequestError("Sum of weights must be positive")
            self.weights = {k: parsed[k] / total for k in required}

    def get_health(self) -> dict[str, Any]:
        """Return service health and active representation mode."""
        with self._lock:
            return {
                "status": "ok",
                "mode": self.mode,
                "embedding_source": self.embedding_source,
                "posts": len(self.posts),
                "users": sum(1 for u in self.users.values() if not u.get("bot")),
                "bots": sum(1 for u in self.users.values() if u.get("bot")),
                "trending": self.active_trending(),
            }

    def _sync_posts_if_mutated(self) -> None:
        """Re-sync cached post arrays if a caller or unit test modified self.posts."""
        if (
            len(self.posts) == len(self._post_recency)
            and all(
                idx < len(self._post_topics) and p["id"] in self._post_idx_by_id
                for idx, p in enumerate(self.posts)
            )
        ):
            return
        if self.posts and all(p["id"] in self._post_idx_by_id for p in self.posts):
            row_ids = [self._post_idx_by_id[p["id"]] for p in self.posts]
            self._post_matrix = self._post_matrix[row_ids]
            self._post_recency = self._post_recency[row_ids]
            self._post_popularity = self._post_popularity[row_ids]
            self._post_topics = [p["tags"][0].lower() for p in self.posts]
            self._post_tags_lower = [[t.lower() for t in p["tags"]] for p in self.posts]
            self.posts_by_id = {p["id"]: p for p in self.posts}
            self._post_idx_by_id = {p["id"]: idx for idx, p in enumerate(self.posts)}
        else:
            self.posts_by_id = {p["id"]: p for p in self.posts}
            self._post_idx_by_id = {p["id"]: idx for idx, p in enumerate(self.posts)}
            self._post_topics = [p["tags"][0].lower() for p in self.posts]
            self._post_tags_lower = [[t.lower() for t in p["tags"]] for p in self.posts]
            self._precompute_post_signals()
            self._precompute_post_vectors()

    def _compute_scores_for_user(
        self, user: dict
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, dict[str, float]]:
        """Compute component and total scores for all posts for a given user."""
        self._sync_posts_if_mutated()
        u_vec: np.ndarray = user["vec"]
        lex = self._lexical_interests(user)
        s_lexical = np.asarray(
            [
                max((lex.get(t, 0.0) * (1.0 if j == 0 else 0.8) for j, t in enumerate(tags)), default=0.0)
                for tags in self._post_tags_lower
            ],
            dtype=np.float32,
        ) if lex else np.zeros(len(self.posts), dtype=np.float32)
        s_lexical = np.clip(s_lexical, 0.0, 1.0)
        # Cold start only when we truly know nothing usable about the person.
        is_cold_start = float(np.linalg.norm(u_vec)) < 1e-8 and float(s_lexical.max(initial=0.0)) <= 0.0

        w_i = self.weights["interest"]
        w_r = self.weights["recency"]
        w_p = self.weights["popularity"]
        w_t = self.weights["trending"]

        if is_cold_start:
            pt_sum = w_p + w_t
            if pt_sum > 0.0:
                eff_w_p = w_p + w_i * (w_p / pt_sum)
                eff_w_t = w_t + w_i * (w_t / pt_sum)
            else:
                eff_w_p = w_p + 0.5 * w_i
                eff_w_t = w_t + 0.5 * w_i
            eff_w_i = 0.0
            eff_w_r = w_r
            s_interest = np.zeros(len(self.posts), dtype=np.float32)
        else:
            eff_w_i, eff_w_r, eff_w_p, eff_w_t = w_i, w_r, w_p, w_t
            raw_dots = self._post_matrix @ u_vec if float(np.linalg.norm(u_vec)) > 1e-8 else np.zeros(len(self.posts))
            s_semantic = np.clip(raw_dots, 0.0, 1.0).astype(np.float32)
            # Exact tag match channel: works for any tag, including brand-new ones that
            # the embedding vocabulary has never seen (e.g. a judge's own "anime" posts).
            s_interest = np.maximum(s_semantic, 0.9 * s_lexical).astype(np.float32)

        s_recency = self._post_recency
        s_popularity = self._post_popularity

        active = self._active_trending_set()
        if active:
            s_trending = np.asarray(
                [1.0 if any(t in active for t in tags) else 0.0 for tags in self._post_tags_lower],
                dtype=np.float32,
            )
        else:
            s_trending = np.zeros(len(self.posts), dtype=np.float32)

        seen_set = user["seen"]
        if seen_set:
            p_seen = np.asarray(
                [0.5 if p["id"] in seen_set else 0.0 for p in self.posts],
                dtype=np.float32,
            )
        else:
            p_seen = np.zeros(len(self.posts), dtype=np.float32)

        total = (
            eff_w_i * s_interest
            + eff_w_r * s_recency
            + eff_w_p * s_popularity
            + eff_w_t * s_trending
            - p_seen
        )
        eff_weights = {
            "interest": eff_w_i,
            "recency": eff_w_r,
            "popularity": eff_w_p,
            "trending": eff_w_t,
        }
        return total, s_interest, s_recency, s_popularity, s_trending, is_cold_start, eff_weights

    def _matched_trending_tag(self, idx: int) -> str | None:
        """Return the first trending tag present on post at idx."""
        active = self._active_trending_set()
        if not active:
            return None
        for tag in self._post_tags_lower[idx]:
            if tag in active:
                return tag
        return None

    def _build_reason(
        self,
        idx: int,
        is_explore: bool,
        is_cold_start: bool,
        s_i: float,
        s_r: float,
        s_p: float,
        s_t: float,
        eff_w: dict[str, float],
    ) -> str:
        """Produce a human-readable explanation for why a post is shown."""
        if is_explore:
            return "Something new to explore"

        matched_trend = self._matched_trending_tag(idx)
        if is_cold_start:
            if s_t > 0.0 and matched_trend:
                return f"Trending now: {matched_trend}"
            return "Popular this week"

        c_i = eff_w["interest"] * s_i
        c_t = eff_w["trending"] * s_t
        c_p = eff_w["popularity"] * s_p
        c_r = eff_w["recency"] * s_r

        topic = self.posts[idx]["tags"][0]
        if s_t > 0.0 and matched_trend and c_t >= max(c_i, c_p):
            return f"Trending now: {matched_trend}"
        if c_i >= max(c_t, c_p, c_r) and s_i > 0.0:
            return f"Because you like {topic}"
        if c_p >= max(c_i, c_t, c_r):
            return "Popular this week"
        return f"Fresh in {topic}"

    def get_feed(
        self,
        user_id: str,
        limit: int = 10,
        apply_diversity: bool = True,
        interests: Any = None,
    ) -> dict[str, Any]:
        """Return a ranked, diversified, and explained feed for ANY user id.

        An unknown id is created on the spot as a new user (cold start), so a judge can
        call /feed/<any-name> directly. Optional interests are merged into the profile.
        """
        with self._lock:
            if not isinstance(limit, int) or limit < 1:
                raise EngineBadRequestError("limit must be a positive integer")
            is_new = user_id not in self.users
            user = self._ensure_user(user_id)
            parsed = parse_interests(interests) if interests not in (None, "", [], {}) else {}
            if parsed:
                self._merge_interests(user, parsed)
            total_scores, s_i, s_r, s_p, s_t, is_cold_start, eff_w = self._compute_scores_for_user(user)

            # Sort all posts deterministically: highest score first, tie-break by post_id ascending.
            ordered_indices = sorted(
                range(len(self.posts)),
                key=lambda idx: (-float(total_scores[idx]), self.posts[idx]["id"]),
            )

            eff_limit = min(limit, len(ordered_indices))
            if not apply_diversity:
                chosen: list[tuple[int, bool]] = [(idx, False) for idx in ordered_indices[:eff_limit]]
            else:
                # Topic affinity from the interest scores themselves, so it works for any
                # interest words (e.g. "football" -> sports posts), not only topic names.
                topic_aff: dict[str, float] = {}
                for t in self._all_topics():
                    rows = [i for i, pt in enumerate(self._post_topics) if pt == t]
                    topic_aff[t] = float(np.mean(s_i[rows])) if rows else 0.0
                max_aff = max(topic_aff.values(), default=0.0)
                known_topics = {
                    t for t, a in topic_aff.items() if max_aff > 0.0 and a >= 0.6 * max_aff
                }
                known_topics |= {t for t in self._all_topics() if user["interests"].get(t, 0.0) > 0.0}
                for pid in user["liked"]:
                    if pid in self.posts_by_id:
                        known_topics.add(self.posts_by_id[pid]["tags"][0].lower())

                selected_set: set[int] = set()
                topic_counts_top10: Counter[str] = Counter()
                chosen = []
                explore_positions = {4, 9}

                for pos in range(eff_limit):
                    chosen_idx: int | None = None
                    is_explore = False

                    if pos < 10:
                        if pos in explore_positions and not is_cold_start:
                            # Prefer best post from topics outside known_topics within diversity cap.
                            for idx in ordered_indices:
                                if idx in selected_set:
                                    continue
                                topic = self._post_topics[idx]
                                if topic not in known_topics and topic_counts_top10[topic] < 3:
                                    chosen_idx = idx
                                    is_explore = True
                                    break
                            # If user has engaged with all 8 topics, explore least-weighted topic within cap.
                            if chosen_idx is None:
                                all_t = self._all_topics()
                                sorted_by_low_weight = sorted(
                                    all_t,
                                    key=lambda t: (topic_aff.get(t, 0.0), t),
                                )
                                low_topics = set(sorted_by_low_weight[: max(1, len(all_t) // 2)])
                                for idx in ordered_indices:
                                    if idx in selected_set:
                                        continue
                                    topic = self._post_topics[idx]
                                    if topic in low_topics and topic_counts_top10[topic] < 3:
                                        chosen_idx = idx
                                        is_explore = True
                                        break

                        if chosen_idx is None:
                            for idx in ordered_indices:
                                if idx in selected_set:
                                    continue
                                topic = self._post_topics[idx]
                                if topic_counts_top10[topic] < 3:
                                    chosen_idx = idx
                                    break

                        # Safety fallback if corpus has too few topics to satisfy cap.
                        if chosen_idx is None:
                            for idx in ordered_indices:
                                if idx not in selected_set:
                                    chosen_idx = idx
                                    break

                        if chosen_idx is not None:
                            topic_counts_top10[self._post_topics[chosen_idx]] += 1
                    else:
                        for idx in ordered_indices:
                            if idx not in selected_set:
                                chosen_idx = idx
                                break

                    if chosen_idx is None:
                        break
                    selected_set.add(chosen_idx)
                    chosen.append((chosen_idx, is_explore))

            items: list[dict[str, Any]] = []
            for rank_idx, (post_idx, is_explore) in enumerate(chosen, start=1):
                p = self.posts[post_idx]
                reason = self._build_reason(
                    idx=post_idx,
                    is_explore=is_explore,
                    is_cold_start=is_cold_start,
                    s_i=float(s_i[post_idx]),
                    s_r=float(s_r[post_idx]),
                    s_p=float(s_p[post_idx]),
                    s_t=float(s_t[post_idx]),
                    eff_w=eff_w,
                )
                items.append(
                    {
                        "rank": rank_idx,
                        "post_id": p["id"],
                        "title": p["title"],
                        "tags": list(p["tags"]),
                        "author": p["author"],
                        "likes": p["likes"],
                        "shares": int(p.get("shares", 0)),
                        "saves": int(p.get("saves", 0)),
                        "views": int(p.get("views", 0)),
                        "created_at": p["created_at"],
                        "score": round(float(total_scores[post_idx]), 4),
                        "reason": reason,
                    }
                )

            return {
                "user_id": user_id,
                "new_user": is_new,
                "cold_start": is_cold_start,
                "mode": self.mode,
                "count": len(items),
                "items": items,
            }

    def interact(
        self,
        user_id: str,
        post_id: str,
        action: str,
        dwell_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Record a user interaction (like, skip, view) and adapt user taste immediately."""
        with self._lock:
            if post_id not in self.posts_by_id:
                raise EngineNotFoundError(f"Post {post_id} not found")
            if action not in ALLOWED_ACTIONS:
                raise EngineBadRequestError(
                    f"Invalid action '{action}'. Allowed actions: {', '.join(ALLOWED_ACTIONS)}"
                )
            if dwell_seconds is not None and (dwell_seconds < 0.0 or dwell_seconds > 600.0):
                raise EngineBadRequestError("dwell_seconds must be between 0 and 600")

            user = self._ensure_user(user_id)
            post = self.posts_by_id[post_id]
            post_idx = self._post_idx_by_id[post_id]
            p_vec = self._post_matrix[post_idx]
            post_tags = [t.lower() for t in post["tags"]]
            main_topic = post_tags[0]

            # Every interaction marks the post as seen.
            user["seen"].add(post_id)
            user.setdefault("saved", set())
            user.setdefault("shared", set())

            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            counted = True  # whether this action changes the post's public counters

            if action in ("share", "save"):
                bucket = "shared" if action == "share" else "saved"
                counter = "shares" if action == "share" else "saves"
                if post_id in user[bucket]:
                    counted = False
                else:
                    user[bucket].add(post_id)
                    post[counter] = int(post.get(counter, 0)) + 1
                    boost = 0.35 if action == "share" else 0.3
                    self._decay_interests(user, 0.95)
                    for tag in post_tags:
                        user["interests"][tag] = min(1.0, user["interests"].get(tag, 0.0) + boost)
                    mix = 0.25 if action == "share" else 0.2
                    if user["behavior_vec"] is None:
                        user["behavior_vec"] = p_vec.copy()
                    else:
                        user["behavior_vec"] = _normalize_vec((1 - mix) * user["behavior_vec"] + mix * p_vec)
                    self._recompute_user_vec(user)
                    verb = "Shared" if action == "share" else "Saved"
                    user["latest_change"] = f"{main_topic} boosted after you {verb.lower()} {post_id}"
                    user["recent_activity"].append(
                        {"action": action, "post_id": post_id, "title": post["title"], "topic": main_topic, "timestamp": now_iso}
                    )

            elif action == "like":
                # E12: Idempotent if already liked.
                if post_id in user["liked"]:
                    counted = False
                else:
                    user["skipped"].discard(post_id)
                    user["liked"].add(post_id)
                    post["likes"] = int(post.get("likes", 0)) + 1

                    before_w = user["interests"].get(main_topic, 0.0)
                    self._decay_interests(user, 0.95)
                    for tag in post_tags:
                        user["interests"][tag] = min(1.0, user["interests"].get(tag, 0.0) + 0.3)

                    if user["behavior_vec"] is None:
                        user["behavior_vec"] = p_vec.copy()
                    else:
                        user["behavior_vec"] = _normalize_vec(0.8 * user["behavior_vec"] + 0.2 * p_vec)

                    self._recompute_user_vec(user)

                    after_w = user["interests"].get(main_topic, 0.0)
                    prev_topic, prev_streak = user["_last_topic_streak"]
                    streak = prev_streak + 1 if prev_topic == main_topic else 1
                    user["_last_topic_streak"] = (main_topic, streak)
                    pct = int(round(max(0.0, after_w - before_w * (0.95 if before_w > 0 else 0.0)) * 100))
                    if streak > 1:
                        user["latest_change"] = f"{main_topic} boosted (+{pct}% on like #{streak})"
                    else:
                        user["latest_change"] = f"{main_topic} +{pct}% after liking {post['id']}"

                    user["recent_activity"].append(
                        {
                            "action": "like",
                            "post_id": post_id,
                            "title": post["title"],
                            "topic": main_topic,
                            "timestamp": now_iso,
                        }
                    )

            elif action == "skip":
                # Idempotent if already skipped.
                if post_id in user["skipped"]:
                    counted = False
                else:
                    if post_id in user["liked"]:
                        post["likes"] = max(0, int(post.get("likes", 0)) - 1)
                    user["liked"].discard(post_id)
                    user["skipped"].add(post_id)

                    self._decay_interests(user, 0.95)
                    for tag in post_tags:
                        new_w = max(0.0, user["interests"].get(tag, 0.0) - 0.1)
                        if new_w <= 1e-4:
                            user["interests"].pop(tag, None)
                        else:
                            user["interests"][tag] = new_w

                    if user["behavior_vec"] is not None:
                        shifted = user["behavior_vec"] - 0.1 * p_vec
                        user["behavior_vec"] = _normalize_vec(shifted) if float(np.linalg.norm(shifted)) > 1e-8 else None

                    self._recompute_user_vec(user)
                    user["_last_topic_streak"] = ("", 0)
                    user["latest_change"] = f"{main_topic} reduced after skipping {post['id']}"
                    user["recent_activity"].append(
                        {
                            "action": "skip",
                            "post_id": post_id,
                            "title": post["title"],
                            "topic": main_topic,
                            "timestamp": now_iso,
                        }
                    )

            elif action == "view":
                post["views"] = int(post.get("views", 0)) + 1
                dwell_note = ""
                if dwell_seconds is not None:
                    if dwell_seconds >= 10.0:
                        self._decay_interests(user, 0.95)
                        for tag in post_tags:
                            user["interests"][tag] = min(1.0, user["interests"].get(tag, 0.0) + 0.1)
                        if user["behavior_vec"] is None:
                            user["behavior_vec"] = p_vec.copy()
                        else:
                            user["behavior_vec"] = _normalize_vec(0.9 * user["behavior_vec"] + 0.1 * p_vec)
                        self._recompute_user_vec(user)
                        user["latest_change"] = f"{main_topic} +10% after {int(round(dwell_seconds))}s view"
                        dwell_note = f" ({int(round(dwell_seconds))}s)"
                    elif dwell_seconds < 2.0:
                        self._decay_interests(user, 0.95)
                        for tag in post_tags:
                            new_w = max(0.0, user["interests"].get(tag, 0.0) - 0.05)
                            if new_w <= 1e-4:
                                user["interests"].pop(tag, None)
                            else:
                                user["interests"][tag] = new_w
                        if user["behavior_vec"] is not None:
                            shifted = user["behavior_vec"] - 0.05 * p_vec
                            user["behavior_vec"] = (
                                _normalize_vec(shifted) if float(np.linalg.norm(shifted)) > 1e-8 else None
                            )
                        self._recompute_user_vec(user)
                        user["latest_change"] = f"{main_topic} -5% after quick skip-view ({dwell_seconds:.1f}s)"
                        dwell_note = f" ({dwell_seconds:.1f}s)"

                user["recent_activity"].append(
                    {
                        "action": f"view{dwell_note}",
                        "post_id": post_id,
                        "title": post["title"],
                        "topic": main_topic,
                        "timestamp": now_iso,
                    }
                )

            if counted:
                self._log_event(user["id"], post, action)
                self._refresh_popularity()
            return {
                "ok": True,
                "post_stats": {k: int(post.get(k, 0)) for k in ("likes", "shares", "saves", "views")},
                "updated_interests": {
                    k: round(float(v), 4)
                    for k, v in sorted(user["interests"].items(), key=lambda kv: (-kv[1], kv[0]))
                },
            }

    @staticmethod
    def _decay_interests(user: dict, factor: float) -> None:
        """Multiply all existing tag weights by decay factor and prune near-zero entries."""
        decayed: dict[str, float] = {}
        for k, v in user["interests"].items():
            nv = v * factor
            if nv > 1e-4:
                decayed[k] = nv
        user["interests"] = decayed

    # ---------- Users: any id, any interests ----------

    def _new_user_obj(self, uid: str, name: str | None, interests: dict[str, float]) -> dict[str, Any]:
        clean_name = str(name).strip() if name and str(name).strip() else f"User {uid}"
        return {
            "id": uid,
            "name": clean_name[:60],
            "interests": dict(interests),
            "declared_interests": dict(interests),
            "true_interests": {},
            "simulated_likes": [],
            "train_likes": [],
            "test_likes": [],
            "liked": set(),
            "skipped": set(),
            "seen": set(),
            "behavior_vec": None,
            "vec": None,
            "recent_activity": [],
            "latest_change": "Profile created from your interests" if interests else "New user: showing popular and trending until you interact",
            "_last_topic_streak": ("", 0),
        }

    def _validate_user_id(self, user_id: Any) -> str:
        uid = str(user_id).strip() if user_id is not None else ""
        if not USER_ID_PATTERN.match(uid):
            raise EngineBadRequestError(
                "user_id must be 1 to 64 characters: letters, digits, and _ . @ : -"
            )
        return uid

    def _ensure_user(self, user_id: Any) -> dict[str, Any]:
        """Return the user, creating a cold-start profile for an id never seen before."""
        uid = self._validate_user_id(user_id)
        if uid not in self.users:
            user_obj = self._new_user_obj(uid, None, {})
            self._recompute_user_vec(user_obj)
            self.users[uid] = user_obj
        return self.users[uid]

    def _merge_interests(self, user: dict[str, Any], parsed: dict[str, float], replace: bool = False) -> None:
        if replace:
            user["interests"] = {}
            user["declared_interests"] = {}
        for tag, w in parsed.items():
            if w <= 0.0:
                user["interests"].pop(tag, None)
                user["declared_interests"].pop(tag, None)
            else:
                user["interests"][tag] = max(w, user["interests"].get(tag, 0.0)) if not replace else w
                user["declared_interests"][tag] = w
        self._recompute_user_vec(user)
        if parsed:
            user["latest_change"] = "Interests updated: " + ", ".join(list(parsed)[:5])

    def update_interests(self, user_id: str, interests: Any, replace: bool = False) -> dict[str, Any]:
        """Add or replace a user's declared interests (creates the user if needed)."""
        with self._lock:
            user = self._ensure_user(user_id)
            self._merge_interests(user, parse_interests(interests), replace=replace)
            return self.get_user(user["id"])

    def create_user(
        self,
        user_id: str | None = None,
        name: str | None = None,
        interests: Any = None,
    ) -> dict[str, Any]:
        """Create a user with optional id, name and interests in any common format."""
        with self._lock:
            if user_id is None or not str(user_id).strip():
                idx = len(self.users) + 1
                while f"user{idx}" in self.users:
                    idx += 1
                uid = f"user{idx}"
            else:
                uid = self._validate_user_id(user_id)

            if uid in self.users:
                raise EngineConflictError(f"User {uid} already exists")

            user_obj = self._new_user_obj(uid, name, parse_interests(interests))
            self._recompute_user_vec(user_obj)
            self.users[uid] = user_obj
            return self.get_user(uid)

    def get_user(self, user_id: str) -> dict[str, Any]:
        """Return public profile and interaction sets for a user."""
        with self._lock:
            if user_id not in self.users:
                raise EngineNotFoundError(f"User {user_id} not found")
            u = self.users[user_id]
            return {
                "id": u["id"],
                "name": u["name"],
                "interests": {
                    k: round(float(v), 4)
                    for k, v in sorted(u["interests"].items(), key=lambda kv: (-kv[1], kv[0]))
                },
                "liked": sorted(u["liked"]),
                "skipped": sorted(u["skipped"]),
                "seen": sorted(u["seen"]),
                "cold_start": float(np.linalg.norm(u["vec"])) < 1e-8,
                "interest_matches": {
                    k: self._term_match.get(re.sub(r"\s+", " ", k.strip().lower().lstrip("#")).strip(), "known")
                    for k in u["declared_interests"]
                },
            }

    def list_users(self) -> list[dict[str, Any]]:
        """Return compact list of all users for UI user picker."""
        with self._lock:
            return [
                {
                    "id": u["id"],
                    "name": u["name"],
                    "interests": {
                        k: round(float(v), 4)
                        for k, v in sorted(u["interests"].items(), key=lambda kv: (-kv[1], kv[0]))
                    },
                }
                for u in self.users.values()
                if not u.get("bot")
            ]

    def get_insights(self, user_id: str) -> dict[str, Any]:
        """Return live insights: interest weights, top-10 feed topic mix, latest change, activity, trending."""
        with self._lock:
            u = self._ensure_user(user_id)
            user_id = u["id"]
            feed = self.get_feed(user_id, limit=10)
            mix_counter = Counter(item["tags"][0] for item in feed["items"])
            feed_topic_mix = dict(sorted(mix_counter.items(), key=lambda kv: (-kv[1], kv[0])))

            interests_list = [
                {"tag": k, "weight": round(float(v), 4)}
                for k, v in sorted(u["interests"].items(), key=lambda kv: (-kv[1], kv[0]))
                if v > 1e-4
            ]

            return {
                "user_id": user_id,
                "interests": interests_list,
                "feed_topic_mix": feed_topic_mix,
                "latest_change": u["latest_change"],
                "recent_activity": list(reversed(u["recent_activity"][-15:])),
                "trending": self.active_trending(),
                "trending_scores": self.trending_scores(),
            }

    def set_trending(self, tags: list[str]) -> dict[str, list[str]]:
        """Replace global trending tag list (empty list allowed)."""
        with self._lock:
            cleaned: list[str] = []
            seen_t: set[str] = set()
            for tag in tags:
                if not isinstance(tag, str):
                    raise EngineBadRequestError("Trending tags must be strings")
                t = tag.strip().lower()
                if t and t not in seen_t:
                    seen_t.add(t)
                    cleaned.append(t)
            self.trending_tags = cleaned
            self.trending_set = set(cleaned)
            return {"trending": list(self.trending_tags)}

    def list_posts(self, tag: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        """List posts optionally filtered by tag."""
        with self._lock:
            if not isinstance(limit, int) or limit < 1:
                raise EngineBadRequestError("limit must be a positive integer")
            norm_tag = tag.strip().lower() if tag and tag.strip() else None
            results: list[dict[str, Any]] = []
            for p in self.posts:
                if norm_tag and norm_tag not in [t.lower() for t in p["tags"]]:
                    continue
                results.append(
                    {
                        "id": p["id"],
                        "title": p["title"],
                        "tags": list(p["tags"]),
                        "author": p["author"],
                        "likes": p["likes"],
                        "shares": int(p.get("shares", 0)),
                        "saves": int(p.get("saves", 0)),
                        "views": int(p.get("views", 0)),
                        "created_at": p["created_at"],
                    }
                )
                if len(results) >= limit:
                    break
            return results

    # ---------- New post creation (item cold start) ----------

    def _vectorize_new_post(self, title: str, tags: list[str]) -> np.ndarray:
        """Build a vector for a brand-new post in the same space as existing posts."""
        if self.mode == "embeddings" and self._model is not None:
            text = f"{title} {' '.join(tags)}"
            emb = self._model.encode([text], normalize_embeddings=True, show_progress_bar=False)[0]
            return _normalize_vec(np.asarray(emb, dtype=np.float32))

        # Precomputed or tag mode: weighted mix of known tag and title-word vectors.
        acc = np.zeros(self._dim, dtype=np.float32)
        for i, tag in enumerate(tags):
            acc += (2.2 if i == 0 else 1.4) * self._vectorize_tag_query(tag)
        for tok in _tokenize(title):
            acc += 0.8 * self._vectorize_tag_query(tok)
        return _normalize_vec(acc)

    def create_post(self, title: str, tags: list[str], author: str | None = None) -> dict[str, Any]:
        """Add a new post at runtime. It is fresh (recency 1.0) and has no likes yet."""
        with self._lock:
            clean_title = str(title or "").strip()
            if not clean_title:
                raise EngineBadRequestError("title must not be empty")
            if isinstance(tags, str):
                tags = [t for t in re.split(r"[,;|]+", tags)]
            if not isinstance(tags, (list, tuple)):
                raise EngineBadRequestError("tags must be a list or a comma-separated string")
            clean_tags: list[str] = []
            for tag in tags or []:
                t = str(tag).strip().lower().lstrip("#")
                if t and t not in clean_tags:
                    clean_tags.append(t)
            if not clean_tags:
                raise EngineBadRequestError("At least one tag is required; the first tag is the main topic")
            if len(clean_tags) > 10:
                raise EngineBadRequestError("At most 10 tags are allowed")
            clean_title = clean_title[:200]

            next_num = 1 + max(
                (int(p["id"][1:]) for p in self.posts if p["id"][1:].isdigit()),
                default=0,
            )
            pid = f"p{next_num}"
            post = {
                "id": pid,
                "title": clean_title,
                "tags": clean_tags,
                "author": (str(author).strip() if author and str(author).strip() else "you"),
                "likes": 0,
                "shares": 0,
                "saves": 0,
                "views": 0,
                # Dataset clock: "now" for this platform, so the post counts as brand new.
                "created_at": REFERENCE_NOW.strftime("%Y-%m-%dT%H:%M:%SZ"),
            }

            vec = self._vectorize_new_post(clean_title, clean_tags)
            self.posts.append(post)
            self.posts_by_id[pid] = post
            self._post_idx_by_id[pid] = len(self.posts) - 1
            self._post_topics.append(clean_tags[0])
            self._post_tags_lower.append(list(clean_tags))
            self._post_matrix = np.vstack([self._post_matrix, vec[None, :]]).astype(np.float32)
            self._post_recency = np.append(self._post_recency, np.float32(1.0)).astype(np.float32)
            # Unknown popularity: start at the median instead of 0 so fresh content gets a fair chance.
            prior = float(np.median(self._post_popularity)) if len(self._post_popularity) else 0.0
            post["_popularity_prior"] = prior
            self._post_popularity = np.append(self._post_popularity, np.float32(prior)).astype(np.float32)

            # New tags are now "known": forget cached lookups for them and refresh the
            # users who already listed one of them as an interest.
            new_tags = set(clean_tags)
            for t in new_tags:
                self._tag_embed_cache.pop(t, None)
                self._term_match.pop(t, None)
            for u in self.users.values():
                if new_tags & set(u["interests"]) or new_tags & set(u["declared_interests"]):
                    self._recompute_user_vec(u)

            return {
                "id": pid,
                "title": post["title"],
                "tags": list(post["tags"]),
                "author": post["author"],
                "likes": 0,
                "created_at": post["created_at"],
            }

    # ---------- Automatic trending (from what people actually do) ----------

    def _log_event(self, user_id: str, post: dict, action: str) -> None:
        self._events.append((time.time(), user_id, post["id"], action))

    def trending_scores(self) -> list[dict[str, Any]]:
        """Tags ranked by engagement in the last 30 minutes (likes, shares, saves, views)."""
        now = time.time()
        scores: dict[str, float] = {}
        people: dict[str, set] = {}
        for ts, uid, pid, action in self._events:
            if now - ts > TREND_WINDOW_SECONDS or pid not in self.posts_by_id:
                continue
            w = ACTION_WEIGHT.get(action, 0.0)
            if w <= 0.0:
                continue
            for j, tag in enumerate(t.lower() for t in self.posts_by_id[pid]["tags"]):
                scores[tag] = scores.get(tag, 0.0) + w * (1.0 if j == 0 else 0.6)
                people.setdefault(tag, set()).add(uid)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return [
            {"tag": t, "score": round(v, 2), "people": len(people[t])}
            for t, v in ranked
            if v >= TREND_MIN_SCORE and len(people[t]) >= 2
        ][:TREND_MAX_TAGS]

    def _active_trending_set(self) -> set[str]:
        auto = {row["tag"] for row in self.trending_scores()} if self.auto_trending else set()
        return auto | self.trending_set

    def active_trending(self) -> list[str]:
        auto = [row["tag"] for row in self.trending_scores()] if self.auto_trending else []
        return auto + [t for t in self.trending_tags if t not in auto]

    # ---------- Live activity simulator (random people, random posts) ----------

    def simulate(self, events: int = 40, new_posts: int = 2, seed: int | None = None) -> dict[str, Any]:
        """Random bot users scroll, like, share and save; a few random posts get published.

        Each burst has a random "hot" topic that gets extra attention, so trending
        appears and shifts on its own, like a real feed.
        """
        with self._lock:
            events = max(0, min(int(events), 500))
            new_posts = max(0, min(int(new_posts), 20))
            rng = random.Random(seed) if seed is not None else self._sim_rng
            for k in range(1, 26):
                bid = f"bot_{k:02d}"
                if bid not in self.users:
                    picks = rng.sample(TOPICS, rng.choice([1, 2]))
                    bot = self._new_user_obj(bid, f"Bot {k}", {t: 1.0 for t in picks})
                    bot["bot"] = True
                    self._recompute_user_vec(bot)
                    self.users[bid] = bot
            bots = [u for u in self.users.values() if u.get("bot")]
            hot_topic = rng.choice(TOPICS)

            created = []
            for _ in range(new_posts):
                item = random_new_post(rng)
                created.append(self.create_post(item["title"], item["tags"], item["author"]))

            ids_by_topic: dict[str, list[str]] = {}
            for p in self.posts:
                ids_by_topic.setdefault(p["tags"][0].lower(), []).append(p["id"])
            actions = ["view", "like", "save", "share", "skip"]
            probs = [0.40, 0.32, 0.12, 0.10, 0.06]
            counts: Counter = Counter()
            for _ in range(events):
                bot = rng.choice(bots)
                if rng.random() < 0.45:
                    topic = hot_topic
                else:
                    liked = [t for t in bot["declared_interests"] if t in ids_by_topic]
                    topic = rng.choice(liked) if liked and rng.random() < 0.8 else rng.choice(list(ids_by_topic))
                pid = rng.choice(ids_by_topic[topic])
                action = rng.choices(actions, probs)[0]
                self.interact(bot["id"], pid, action, dwell_seconds=None)
                counts[action] += 1
            return {
                "events": events,
                "actions": dict(counts),
                "hot_topic": hot_topic,
                "new_posts": created,
                "trending": self.trending_scores(),
            }

    def create_posts(self, posts: list[dict[str, Any]]) -> dict[str, Any]:
        """Add many posts at once (a judge may bring their own catalogue)."""
        with self._lock:
            if not isinstance(posts, list) or not posts:
                raise EngineBadRequestError("posts must be a non-empty list")
            if len(posts) > 1000:
                raise EngineBadRequestError("At most 1000 posts per request")
            created, errors = [], []
            for i, item in enumerate(posts):
                try:
                    if not isinstance(item, dict):
                        raise EngineBadRequestError("each post must be an object")
                    created.append(self.create_post(item.get("title", ""), item.get("tags") or [], item.get("author")))
                except EngineBadRequestError as exc:
                    errors.append({"index": i, "error": str(exc)})
            return {"created": len(created), "posts": created, "errors": errors}

    def reset(self) -> dict[str, bool]:
        """Restore seed posts, users, and clear trending tags."""
        with self._lock:
            self._tag_embed_cache.clear()
            self._term_match.clear()
            self._init_data_and_vectors(rebuild_post_vectors=False)
            return {"ok": True}


if __name__ == "__main__":
    eng = RecommendationEngine()
    print("Health:", eng.get_health())
    f1 = eng.get_feed("u1", limit=10)
    print("u1 top 5:", [(i["rank"], i["post_id"], i["tags"][0], i["score"], i["reason"]) for i in f1["items"][:5]])
    f6 = eng.get_feed("u6", limit=10)
    print("u6 cold start top 5:", [(i["rank"], i["post_id"], i["tags"][0], i["score"], i["reason"]) for i in f6["items"][:5]])
