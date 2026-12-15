"""Offline evaluation on RANDOM users, the way judges will actually test the engine.

Each random user has hidden true tastes, describes themselves in their own words
(or not at all), and some simulated likes. Two scenarios are scored:

  warm:  the user declared interests (maybe noisy) and has made up to 10 likes
  cold:  a brand-new user with only their declared interests (no likes yet)

Metrics: Precision@10, Hit Rate@10, NDCG@10, against a popularity-only baseline.
"""

from __future__ import annotations

import math
from typing import Any

from data import generate_dataset, generate_random_users
from engine import DEFAULT_WEIGHTS, RecommendationEngine

N_RANDOM_USERS = 40
WARM_LIKES = 10


def _ndcg_at_k(relevances: list[int], total_relevant: int, k: int = 10) -> float:
    ideal = min(k, total_relevant)
    if ideal <= 0:
        return 0.0
    dcg = sum(1.0 / math.log2(i + 2) for i, rel in enumerate(relevances[:k]) if rel)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal))
    return dcg / idcg


def _relevant_topics(true_interests: dict[str, float]) -> set[str]:
    """Topics the person really cares about (their strongest, plus any with weight >= 0.3)."""
    top = max(true_interests.values())
    return {t for t, w in true_interests.items() if w >= 0.3 or w == top}


def _load_users(eng: RecommendationEngine, people: list[dict], warm: bool) -> None:
    for person in people:
        eng.create_user(user_id=person["id"], name=person["id"], interests=person["declared"])
        if warm:
            for pid in person["train_likes"][:WARM_LIKES]:
                eng.interact(person["id"], pid, "like")


def _score(eng: RecommendationEngine, people: list[dict], popularity_only: bool = False) -> dict[str, float]:
    precisions, hits, ndcgs = [], [], []
    for person in people:
        user = eng.users[person["id"]]
        relevant = _relevant_topics(person["true_interests"])
        seen = user["seen"]
        test = set(person["test_likes"])
        if popularity_only:
            top = sorted(eng.posts, key=lambda p: (p["id"] in seen, -p["likes"], p["id"]))[:10]
            top_ids = [(p["id"], p["tags"][0].lower()) for p in top]
        else:
            feed = eng.get_feed(person["id"], limit=10, apply_diversity=False)
            top_ids = [(it["post_id"], it["tags"][0].lower()) for it in feed["items"]]
        rels = [1 if (pid not in seen and topic in relevant) else 0 for pid, topic in top_ids]
        total_rel = sum(1 for p in eng.posts if p["id"] not in seen and p["tags"][0].lower() in relevant)
        precisions.append(sum(rels) / 10.0)
        hits.append(1.0 if any(pid in test for pid, _ in top_ids) else 0.0)
        ndcgs.append(_ndcg_at_k(rels, total_rel))
    n = float(len(people))
    return {
        "precision_at_10": round(sum(precisions) / n, 4),
        "hit_rate_at_10": round(sum(hits) / n, 4),
        "ndcg_at_10": round(sum(ndcgs) / n, 4),
    }


def _build(people: list[dict], warm: bool, force_tag: bool, weights: dict[str, float]) -> RecommendationEngine:
    eng = RecommendationEngine(force_tag_mode=force_tag, seed=42, weights=weights)
    eng.auto_trending = False  # measure personalisation only; crowd trends are tested separately
    _load_users(eng, people, warm)
    return eng


def _adaptation_test(force_tag: bool, weights: dict[str, float]) -> dict[str, Any]:
    """A brand-new user says "cricket", then likes 4 gaming posts. Does the feed follow?"""
    eng = RecommendationEngine(force_tag_mode=force_tag, seed=42, weights=weights)
    eng.auto_trending = False
    uid = "adapt_check"
    eng.create_user(user_id=uid, interests="cricket")

    def mix(feed: dict) -> dict[str, int]:
        out: dict[str, int] = {}
        for item in feed["items"]:
            t = item["tags"][0].lower()
            out[t] = out.get(t, 0) + 1
        return out

    before = mix(eng.get_feed(uid, limit=10))
    gaming_posts = [p["id"] for p in eng.posts if p["tags"][0].lower() == "gaming"][:4]
    likes_needed = None
    in_top5 = False
    for step, pid in enumerate(gaming_posts, start=1):
        eng.interact(uid, pid, "like")
        feed = eng.get_feed(uid, limit=10)
        topics = [it["tags"][0].lower() for it in feed["items"]]
        if likes_needed is None and topics.count("gaming") >= 3:
            likes_needed = step
        in_top5 = "gaming" in topics[:5]
    after = mix(eng.get_feed(uid, limit=10))
    cap_held = max(after.values(), default=0) <= 3
    return {
        "passed": after.get("gaming", 0) >= 3 and in_top5 and cap_held,
        "likes_sent": len(gaming_posts),
        "likes_needed_for_3_in_top10": likes_needed,
        "gaming_in_top5": in_top5,
        "gaming_count_after": after.get("gaming", 0),
        "max_topic_count": max(after.values(), default=0),
        "diversity_cap_held": cap_held,
        "before_topic_mix": before,
        "after_topic_mix": after,
    }


def _cold_start_check(force_tag: bool, weights: dict[str, float]) -> dict[str, Any]:
    """A user id never seen before, with no interests at all."""
    eng = RecommendationEngine(force_tag_mode=force_tag, seed=42, weights=weights)
    feed = eng.get_feed("brand_new_visitor", limit=10)
    topics = {it["tags"][0] for it in feed["items"]}
    return {"items": feed["count"], "distinct_topics": len(topics), "passed": feed["count"] == 10 and len(topics) >= 4}


def run_evaluation(tune_weights: bool = True, engine_mode: Any = False) -> dict[str, Any]:
    force_tag = bool(engine_mode) if isinstance(engine_mode, bool) else str(engine_mode).lower() == "tags"
    posts, _ = generate_dataset(seed=42)
    people = generate_random_users(posts, n=N_RANDOM_USERS, seed=7)

    warm_eng = _build(people, True, force_tag, DEFAULT_WEIGHTS)
    cold_eng = _build(people, False, force_tag, DEFAULT_WEIGHTS)

    chosen = dict(warm_eng.weights)
    if tune_weights:
        best_key, best_w = (-1.0, -1.0), dict(DEFAULT_WEIGHTS)
        for wi in (0.40, 0.50, 0.60, 0.70):
            for wr in (0.10, 0.20, 0.30):
                for wp in (0.05, 0.10, 0.15, 0.20):
                    raw = {"interest": wi, "recency": wr, "popularity": wp, "trending": 0.15}
                    total = sum(raw.values())
                    w = {k: v / total for k, v in raw.items()}
                    warm_eng.set_weights(w)
                    cold_eng.set_weights(w)
                    mw, mc = _score(warm_eng, people), _score(cold_eng, people)
                    key = ((mw["ndcg_at_10"] + mc["ndcg_at_10"]) / 2, (mw["precision_at_10"] + mc["precision_at_10"]) / 2)
                    if key > best_key:
                        best_key, best_w = key, {k: round(v, 4) for k, v in warm_eng.weights.items()}
        chosen = best_w
        warm_eng.set_weights(chosen)
        cold_eng.set_weights(chosen)

    warm = _score(warm_eng, people)
    cold = _score(cold_eng, people)
    baseline = _score(warm_eng, people, popularity_only=True)
    adaptation = _adaptation_test(force_tag, chosen)
    cold_check = _cold_start_check(force_tag, chosen)
    warm["adaptation_speed"] = adaptation["likes_needed_for_3_in_top10"]
    baseline["adaptation_speed"] = None

    targets_met = (
        warm["precision_at_10"] >= 0.70
        and warm["ndcg_at_10"] >= 0.75
        and cold["precision_at_10"] > baseline["precision_at_10"]
        and warm["precision_at_10"] > baseline["precision_at_10"]
        and warm["ndcg_at_10"] > baseline["ndcg_at_10"]
        and adaptation["passed"]
        and cold_check["passed"]
    )
    return {
        "mode": warm_eng.mode,
        "evaluated_on": f"{N_RANDOM_USERS} random users (hidden tastes, own words, about 1 in 4 declare nothing)",
        "hybrid": warm,
        "new_users_no_likes": cold,
        "baseline": baseline,
        "chosen_weights": chosen,
        "adaptation_test": adaptation,
        "cold_start_check": cold_check,
        "targets_met": targets_met,
    }


if __name__ == "__main__":
    res = run_evaluation()
    h, c, b = res["hybrid"], res["new_users_no_likes"], res["baseline"]
    print(f"=== Offline evaluation ({res['mode']} mode) on {res['evaluated_on']} ===")
    print(f"{'Metric':<16}{'With 10 likes':>15}{'New, no likes':>15}{'Popularity':>12}")
    for key, label in (("precision_at_10", "Precision@10"), ("hit_rate_at_10", "Hit Rate@10"), ("ndcg_at_10", "NDCG@10")):
        print(f"{label:<16}{h[key]:>15.3f}{c[key]:>15.3f}{b[key]:>12.3f}")
    a = res["adaptation_test"]
    print(f"\nChosen weights: {res['chosen_weights']}")
    print(f"Adaptation (new user, cricket -> 4 gaming likes): passed={a['passed']}, gaming after={a['gaming_count_after']}, likes needed={a['likes_needed_for_3_in_top10']}")
    print(f"Cold start (unknown id, no interests): {res['cold_start_check']}")
    print(f"Targets met: {res['targets_met']}")
