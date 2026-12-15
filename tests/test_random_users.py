"""Hidden-test style checks: random judges with their own ids, words, typos and posts."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from main import app  # noqa: E402


@pytest.fixture()
def client():
    with TestClient(app) as c:
        c.post("/reset")
        yield c
        c.post("/reset")


def _topics(feed: dict) -> list[str]:
    return [item["tags"][0] for item in feed["items"]]


@pytest.mark.parametrize(
    "interests",
    [
        {"cricket": 0.9},
        ["cricket"],
        "cricket, psl",
        [{"tag": "cricket", "weight": 1}],
        {"#Cricket ": "high"},
    ],
)
def test_interest_formats_all_work(client: TestClient, interests) -> None:
    r = client.post("/users", json={"user_id": "judge_fmt", "interests": interests})
    assert r.status_code == 201, r.text
    feed = client.get("/feed/judge_fmt").json()
    assert _topics(feed)[0] == "cricket"


def test_interests_in_feed_query(client: TestClient) -> None:
    feed = client.get("/feed/walk_in_judge?interests=gaming,esports").json()
    assert feed["new_user"] is True
    assert _topics(feed)[:3].count("gaming") >= 2


def test_feed_by_query_param(client: TestClient) -> None:
    r = client.get("/feed?user_id=query_judge&interests=food")
    assert r.status_code == 200
    assert _topics(r.json())[0] == "food"
    assert client.get("/feed").status_code == 422


@pytest.mark.parametrize(
    "word,topic",
    [
        ("football", "cricket"),       # synonym -> sports
        ("programming", "tech"),       # synonym -> coding
        ("video games", "gaming"),     # synonym
        ("crikcet", "cricket"),        # typo
        ("bitcoin", "finance"),        # synonym -> crypto
        ("gym", "fitness"),            # known sub-tag
    ],
)
def test_everyday_words_and_typos(client: TestClient, word: str, topic: str) -> None:
    client.post("/users", json={"user_id": "judge_word", "interests": [word]})
    feed = client.get("/feed/judge_word").json()
    assert topic in _topics(feed)[:3], (word, _topics(feed))
    matches = client.get("/users/judge_word").json()["interest_matches"]
    assert matches[word] != "unmatched"


def test_completely_unknown_interest_still_gives_feed(client: TestClient) -> None:
    r = client.post("/users", json={"user_id": "judge_odd", "interests": ["zxqv"]})
    assert r.status_code == 201
    feed = client.get("/feed/judge_odd").json()
    assert feed["count"] == 10
    assert len(set(_topics(feed))) >= 4


def test_interact_creates_unknown_user_and_adapts(client: TestClient) -> None:
    gaming = client.get("/posts?tag=gaming&limit=4").json()
    for post in gaming:
        r = client.post("/interact", json={"user_id": "fresh_judge", "post_id": post["id"], "action": "like"})
        assert r.status_code == 200
    feed = client.get("/feed/fresh_judge").json()
    assert feed["cold_start"] is False
    assert _topics(feed)[0] == "gaming"


def test_update_interests_endpoint(client: TestClient) -> None:
    client.post("/users", json={"user_id": "changer", "interests": "cricket"})
    assert _topics(client.get("/feed/changer").json())[0] == "cricket"
    r = client.put("/users/changer/interests", json={"interests": "music", "replace": True})
    assert r.status_code == 200
    assert _topics(client.get("/feed/changer").json())[0] == "music"


def test_judge_brings_own_posts(client: TestClient) -> None:
    posts = [
        {"title": "Top 10 anime of the season", "tags": ["anime", "animation"]},
        {"title": "Anime opening songs ranked", "tags": "anime, music"},
        {"title": "Studio Ghibli film guide", "tags": ["anime", "movies"]},
        {"title": "", "tags": ["anime"]},
    ]
    r = client.post("/posts/bulk", json={"posts": posts})
    assert r.status_code == 201
    body = r.json()
    assert body["created"] == 3 and len(body["errors"]) == 1
    client.post("/users", json={"user_id": "anime_fan", "interests": ["anime"]})
    feed = client.get("/feed/anime_fan").json()
    assert _topics(feed)[0] == "anime"
    assert "anime" in client.get("/topics").json()["topics"]


def test_many_random_users_never_crash(client: TestClient) -> None:
    words = ["cricket", "ai", "pizza", "", "gym", "travel", "?!", "music", "stocks", "unknownthing"]
    for i in range(60):
        uid = f"stress_{i}"
        feed = client.get(f"/feed/{uid}?interests={words[i % len(words)]}&limit={1 + i % 30}")
        assert feed.status_code == 200
        assert feed.json()["count"] == 1 + i % 30
        assert client.get(f"/users/{uid}/insights").status_code == 200


def test_metrics_evaluated_on_random_users(client: TestClient) -> None:
    m = client.get("/metrics").json()
    assert "random users" in m["evaluated_on"]
    assert m["targets_met"] is True
    assert m["new_users_no_likes"]["precision_at_10"] > m["baseline"]["precision_at_10"]
    assert m["cold_start_check"]["passed"] is True


def test_share_save_change_post_stats(client: TestClient) -> None:
    before = client.get("/posts?limit=1").json()[0]
    pid = before["id"]
    for action in ("like", "share", "save", "view"):
        r = client.post("/interact", json={"user_id": "stats_judge", "post_id": pid, "action": action})
        assert r.status_code == 200
    after = r.json()["post_stats"]
    assert after["likes"] == before["likes"] + 1
    assert after["shares"] == before["shares"] + 1
    assert after["saves"] == before["saves"] + 1
    assert after["views"] == before["views"] + 1
    # Repeating like/share/save by the same person does not inflate counters
    again = client.post("/interact", json={"user_id": "stats_judge", "post_id": pid, "action": "share"}).json()["post_stats"]
    assert again["shares"] == after["shares"]


def test_trending_emerges_without_manual_setting(client: TestClient) -> None:
    assert client.get("/trending").json()["trending"] == []
    music = client.get("/posts?tag=music&limit=10").json()
    for i, post in enumerate(music):
        client.post("/interact", json={"user_id": f"crowd_{i % 4}", "post_id": post["id"], "action": "share"})
    trending = client.get("/trending").json()["trending"]
    assert trending and trending[0] == "music"
    feed = client.get("/feed/someone_new").json()
    assert any(item["reason"].startswith("Trending now") for item in feed["items"])


def test_simulator_makes_stats_and_trends_move(client: TestClient) -> None:
    r = client.post("/simulate", json={"events": 120, "new_posts": 3, "seed": 1})
    assert r.status_code == 200
    body = r.json()
    assert len(body["new_posts"]) == 3 and body["trending"]
    health = client.get("/health").json()
    assert health["bots"] > 0 and health["trending"]
    assert all(not u["id"].startswith("bot_") for u in client.get("/users").json())
