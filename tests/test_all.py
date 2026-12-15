"""Comprehensive end-to-end verification suite for Smart Content Discovery Engine (NEXATHON 2026).

Supports running both via `python -m pytest tests/test_all.py -v` and directly via `python tests/test_all.py`.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import html.parser
import inspect
import subprocess
import sys
import time
import traceback
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

try:
    import pytest  # type: ignore

    HAS_PYTEST = True
except ModuleNotFoundError:
    HAS_PYTEST = False

    class _Mark:
        @staticmethod
        def parametrize(argnames: str, argvalues: list):
            def decorator(fn):
                fn._parametrize = (argnames, argvalues)
                return fn

            return decorator

    class _PytestShim:
        mark = _Mark()

        @staticmethod
        def fixture(*args, **kwargs):
            def decorator(fn):
                fn._is_fixture = True
                return fn

            return decorator

        @staticmethod
        def fail(msg: str) -> None:
            raise AssertionError(msg)

    pytest = _PytestShim()  # type: ignore

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engine import RecommendationEngine  # noqa: E402
from main import app  # noqa: E402


@pytest.fixture()
def client():
    """Provide a TestClient with lifespan initialized and state reset before/after each test."""
    with TestClient(app) as test_client:
        res = test_client.post("/reset")
        assert res.status_code == 200
        yield test_client
        test_client.post("/reset")


def _get_posts_by_topic(client: TestClient, topic: str, limit: int = 50) -> list[dict]:
    resp = client.get(f"/posts?tag={topic}&limit={limit}")
    assert resp.status_code == 200
    return resp.json()


def test_health_and_startup(client: TestClient) -> None:
    """1. Startup & /health checks."""
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["mode"] in ("embeddings", "tags")
    assert data["posts"] == 240
    assert data["users"] >= 6


def test_different_users_get_different_feeds(client: TestClient) -> None:
    """FR-05: Two users with different interests receive different top 10 feeds."""
    f1 = client.get("/feed/u1?limit=10").json()
    f2 = client.get("/feed/u2?limit=10").json()
    ids1 = [item["post_id"] for item in f1["items"]]
    ids2 = [item["post_id"] for item in f2["items"]]
    assert len(ids1) == 10
    assert len(ids2) == 10
    assert ids1 != ids2
    for idx, item in enumerate(f1["items"], start=1):
        assert item["rank"] == idx
        assert isinstance(item["score"], (int, float))
        assert isinstance(item["reason"], str) and len(item["reason"]) > 0


def test_e1_cold_start_user(client: TestClient) -> None:
    """E1: Cold start user u6 -> 200, full feed, popular/trending/diverse, expected reasons."""
    resp = client.get("/feed/u6?limit=10")
    assert resp.status_code == 200
    data = resp.json()
    assert data["user_id"] == "u6"
    assert data["count"] == 10
    assert len(data["items"]) == 10

    topic_counts: dict[str, int] = {}
    for item in data["items"]:
        main_topic = item["tags"][0]
        topic_counts[main_topic] = topic_counts.get(main_topic, 0) + 1
        reason = item["reason"]
        assert reason == "Popular this week" or reason.startswith("Trending now")

    assert all(cnt <= 3 for cnt in topic_counts.values()), f"Diversity cap violated: {topic_counts}"
    assert len(topic_counts) >= 4, f"Expected diverse topics for cold start, got {topic_counts}"


def test_e2_unknown_user_gets_cold_start_feed(client: TestClient) -> None:
    """E2 (updated): judges arrive as random users. An unknown id gets a cold-start feed, not 404."""
    resp = client.get("/feed/u99")
    assert resp.status_code == 200
    body = resp.json()
    assert body["new_user"] is True
    assert body["count"] == 10
    assert client.get("/users/u99").status_code == 200  # now exists
    assert client.get("/feed/u99").json()["new_user"] is False
    # Invalid ids are still rejected cleanly
    assert client.get("/feed/bad%20id%20!!").status_code == 400
    assert client.get("/feed/" + "x" * 65).status_code == 400


def test_e3_unknown_post_404(client: TestClient) -> None:
    """E3: Unknown post id on /interact -> 404 with detail containing post id."""
    resp = client.post("/interact", json={"user_id": "u1", "post_id": "p999", "action": "like"})
    assert resp.status_code == 404
    body = resp.json()
    assert "detail" in body
    assert "p999" in body["detail"]


def test_e4_invalid_action_422(client: TestClient) -> None:
    """E4: Invalid action (e.g. 'love') -> 422 listing allowed actions."""
    resp = client.post("/interact", json={"user_id": "u1", "post_id": "p1", "action": "love"})
    assert resp.status_code == 422
    detail_str = str(resp.json()).lower()
    for allowed in ("like", "skip", "view"):
        assert allowed in detail_str, f"Allowed action '{allowed}' not listed in 422 response: {detail_str}"


@pytest.mark.parametrize("bad_limit", ["0", "-5", "abc", "1001"])
def test_e5_invalid_limit_422(client: TestClient, bad_limit: str) -> None:
    """E5: limit=0, -5, 'abc', 1001 -> 422 validation error, no crash."""
    resp = client.get(f"/feed/u1?limit={bad_limit}")
    assert resp.status_code == 422
    assert "detail" in resp.json()


def test_e6_limit_larger_than_available_posts() -> None:
    """E6: limit larger than available posts -> returns all available posts, count matches real length."""
    eng = RecommendationEngine(force_tag_mode=True)
    eng.posts = eng.posts[:5]
    eng.posts_by_id = {p["id"]: p for p in eng.posts}
    feed = eng.get_feed("u1", limit=10)
    assert feed["count"] == 5
    assert len(feed["items"]) == 5


def test_e7_user_seen_every_post(client: TestClient) -> None:
    """E7: User has seen every post -> full feed of seen posts ranked by score, never empty."""
    posts = client.get("/posts?limit=240").json()
    assert len(posts) == 240
    for post in posts:
        r = client.post(
            "/interact",
            json={"user_id": "u1", "post_id": post["id"], "action": "view", "dwell_seconds": 5.0},
        )
        assert r.status_code == 200

    feed = client.get("/feed/u1?limit=10").json()
    assert feed["count"] == 10
    assert len(feed["items"]) == 10
    scores = [item["score"] for item in feed["items"]]
    assert all(isinstance(s, (int, float)) for s in scores)


def test_e8_sudden_interest_change(client: TestClient) -> None:
    """E8: u1 (cricket fan) likes 4 gaming posts -> gaming in top 5 AND >= 3 of top 10 on next request."""
    gaming_posts = _get_posts_by_topic(client, "gaming", limit=10)
    assert len(gaming_posts) >= 4
    for post in gaming_posts[:4]:
        r = client.post("/interact", json={"user_id": "u1", "post_id": post["id"], "action": "like"})
        assert r.status_code == 200

    feed = client.get("/feed/u1?limit=10").json()
    items = feed["items"]
    assert len(items) == 10
    top5_topics = [item["tags"][0] for item in items[:5]]
    top10_topics = [item["tags"][0] for item in items]
    assert "gaming" in top5_topics, f"Expected gaming in top 5, got {top5_topics}"
    assert top10_topics.count("gaming") >= 3, f"Expected >= 3 gaming in top 10, got {top10_topics}"


def test_e9_diversity_cap_repeated_likes(client: TestClient) -> None:
    """E9: Repeated likes on one topic only -> diversity cap still limits that topic to <= 3 in top 10."""
    tech_posts = _get_posts_by_topic(client, "tech", limit=20)
    for post in tech_posts[:10]:
        r = client.post("/interact", json={"user_id": "u2", "post_id": post["id"], "action": "like"})
        assert r.status_code == 200

    feed = client.get("/feed/u2?limit=10").json()
    items = feed["items"]
    assert len(items) == 10
    counts: dict[str, int] = {}
    for item in items:
        t = item["tags"][0]
        counts[t] = counts.get(t, 0) + 1
    assert all(c <= 3 for c in counts.values()), f"Diversity cap violated: {counts}"


def test_e10_trending_unfollowed_tag(client: TestClient) -> None:
    """E10: Trending set to tag user does not follow -> those posts rise, personal interests still lead."""
    before = client.get("/feed/u1?limit=10").json()["items"]
    before_travel = sum(1 for item in before if "travel" in item["tags"])

    r = client.post("/trending", json={"tags": ["travel"]})
    assert r.status_code == 200
    assert r.json()["trending"] == ["travel"]

    after = client.get("/feed/u1?limit=10").json()["items"]
    after_travel = sum(1 for item in after if "travel" in item["tags"])
    assert after_travel >= before_travel
    assert after_travel >= 1
    assert after[0]["tags"][0] == "cricket"


def test_e11_trending_unknown_or_empty(client: TestClient) -> None:
    """E11: Trending set to unknown tag or empty list [] -> 200 accepted, no error."""
    r1 = client.post("/trending", json={"tags": ["nonexistent_xyz_tag"]})
    assert r1.status_code == 200
    assert r1.json()["trending"] == ["nonexistent_xyz_tag"]
    feed1 = client.get("/feed/u1?limit=10")
    assert feed1.status_code == 200
    assert len(feed1.json()["items"]) == 10

    r2 = client.post("/trending", json={"tags": []})
    assert r2.status_code == 200
    assert r2.json()["trending"] == []
    feed2 = client.get("/feed/u1?limit=10")
    assert feed2.status_code == 200
    assert len(feed2.json()["items"]) == 10


def test_e12_duplicate_like_idempotent(client: TestClient) -> None:
    """E12: Duplicate like on same post -> idempotent (second like does not double weight)."""
    gaming_posts = _get_posts_by_topic(client, "gaming", limit=5)
    target_id = gaming_posts[0]["id"]

    r1 = client.post("/interact", json={"user_id": "u1", "post_id": target_id, "action": "like"})
    assert r1.status_code == 200
    interests_after_first = r1.json()["updated_interests"]
    feed_after_first = [i["post_id"] for i in client.get("/feed/u1?limit=10").json()["items"]]

    r2 = client.post("/interact", json={"user_id": "u1", "post_id": target_id, "action": "like"})
    assert r2.status_code == 200
    interests_after_second = r2.json()["updated_interests"]
    feed_after_second = [i["post_id"] for i in client.get("/feed/u1?limit=10").json()["items"]]

    assert interests_after_second == interests_after_first
    assert feed_after_second == feed_after_first


def test_e13_new_user_unknown_tags(client: TestClient) -> None:
    """E13: New user created with interests in unknown tags -> 201, accepted, returns sensible feed."""
    r = client.post(
        "/users",
        json={
            "user_id": "u_custom_1",
            "name": "Crypto & Python Fan",
            "interests": {"blockchain_web3": 0.9, "programming_python": 0.8},
        },
    )
    assert r.status_code == 201
    created = r.json()
    assert created["id"] == "u_custom_1"

    feed_resp = client.get("/feed/u_custom_1?limit=10")
    assert feed_resp.status_code == 200
    feed = feed_resp.json()
    assert feed["count"] == 10
    assert len(feed["items"]) == 10


def test_e14_create_existing_user_conflict(client: TestClient) -> None:
    """E14: Creating user id that already exists -> 409 conflict."""
    r = client.post("/users", json={"user_id": "u1", "name": "Duplicate", "interests": {"tech": 1.0}})
    assert r.status_code == 409
    assert "detail" in r.json()


def test_e15_missing_or_malformed_json(client: TestClient) -> None:
    """E15: Missing or malformed JSON body -> 422 validation error."""
    r_missing = client.post("/interact", json={"user_id": "u1"})
    assert r_missing.status_code == 422

    r_malformed = client.post(
        "/interact",
        content=b"{not valid json",
        headers={"Content-Type": "application/json"},
    )
    assert r_malformed.status_code == 422


def test_e16_force_tag_mode() -> None:
    """E16: Engine in force_tag_mode=True -> health reports mode: 'tags', feed works cleanly."""
    eng = RecommendationEngine(force_tag_mode=True)
    health = eng.get_health()
    assert health["status"] == "ok"
    assert health["mode"] == "tags"
    assert health["posts"] == 240
    assert health["users"] >= 6

    feed = eng.get_feed("u1", limit=10)
    assert feed["mode"] == "tags"
    assert feed["count"] == 10
    assert len(feed["items"]) == 10


def test_e17_concurrent_and_fast_requests(client: TestClient) -> None:
    """E17: Many fast concurrent/sequential requests -> consistent results, no shared-state corruption."""
    def call_feed(uid: str) -> list[str]:
        resp = client.get(f"/feed/{uid}?limit=10")
        assert resp.status_code == 200
        return [item["post_id"] for item in resp.json()["items"]]

    baseline_u1 = call_feed("u1")
    baseline_u2 = call_feed("u2")

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(call_feed, "u1" if i % 2 == 0 else "u2") for i in range(40)]
        for idx, fut in enumerate(futures):
            res = fut.result()
            expected = baseline_u1 if idx % 2 == 0 else baseline_u2
            assert res == expected


def test_e18_determinism(client: TestClient) -> None:
    """E18: Same request twice with no state change -> identical feed order both times."""
    r1 = client.get("/feed/u3?limit=10").json()
    r2 = client.get("/feed/u3?limit=10").json()
    assert [i["post_id"] for i in r1["items"]] == [i["post_id"] for i in r2["items"]]
    assert [i["score"] for i in r1["items"]] == [i["score"] for i in r2["items"]]


def test_dwell_time_signals(client: TestClient) -> None:
    """FR-19: Dwell time >= 10s boosts tag, < 2s penalizes tag."""
    food_posts = _get_posts_by_topic(client, "food", limit=5)
    target_food = food_posts[0]

    r_long = client.post(
        "/interact",
        json={"user_id": "u1", "post_id": target_food["id"], "action": "view", "dwell_seconds": 15.0},
    )
    assert r_long.status_code == 200
    food_weight_after_long = r_long.json()["updated_interests"].get("food", 0.0)
    assert food_weight_after_long > 0.0

    before_cricket = client.get("/users/u1").json()["interests"].get("cricket", 0.0)
    cricket_posts = _get_posts_by_topic(client, "cricket", limit=5)
    r_short = client.post(
        "/interact",
        json={"user_id": "u1", "post_id": cricket_posts[0]["id"], "action": "view", "dwell_seconds": 1.0},
    )
    assert r_short.status_code == 200
    after_cricket = r_short.json()["updated_interests"].get("cricket", 0.0)
    assert after_cricket < before_cricket


def test_insights_posts_metrics_reset_and_docs(client: TestClient) -> None:
    """Verify /users/{id}/insights, /posts, /metrics, /reset, /, and /docs."""
    ins_resp = client.get("/users/u1/insights")
    assert ins_resp.status_code == 200
    ins = ins_resp.json()
    assert ins["user_id"] == "u1"
    assert isinstance(ins["interests"], list)
    assert isinstance(ins["feed_topic_mix"], dict)
    assert "latest_change" in ins
    assert isinstance(ins["recent_activity"], list)
    assert isinstance(ins["trending"], list)

    posts_resp = client.get("/posts?tag=cricket&limit=50")
    assert posts_resp.status_code == 200
    cricket_posts = posts_resp.json()
    assert len(cricket_posts) == 30

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    m = metrics_resp.json()
    assert m["hybrid"]["precision_at_10"] >= 0.70
    assert m["hybrid"]["ndcg_at_10"] >= 0.75
    assert m["hybrid"]["precision_at_10"] > m["baseline"]["precision_at_10"]
    assert m["hybrid"]["ndcg_at_10"] > m["baseline"]["ndcg_at_10"]
    assert m["targets_met"] is True

    client.post("/trending", json={"tags": ["music"]})
    client.post("/users", json={"user_id": "temp_user", "name": "Temp", "interests": {"music": 1.0}})
    reset_resp = client.post("/reset")
    assert reset_resp.status_code == 200
    assert reset_resp.json()["ok"] is True
    assert client.get("/users/temp_user").status_code == 404
    assert client.get("/users/u1/insights").json()["trending"] == []

    html_resp = client.get("/")
    assert html_resp.status_code == 200
    assert "text/html" in html_resp.headers["content-type"]
    html_text = html_resp.text
    assert "Smart Content Discovery" in html_text
    assert "/feed/" in html_text
    assert "/interact" in html_text
    assert "/trending" in html_text
    assert "/metrics" in html_text

    class _CheckParser(html.parser.HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.scripts: list[str] = []
            self._in_script = False

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if tag == "script":
                self._in_script = True

        def handle_endtag(self, tag: str) -> None:
            if tag == "script":
                self._in_script = False

        def handle_data(self, data: str) -> None:
            if self._in_script and data.strip():
                self.scripts.append(data)

    parser = _CheckParser()
    parser.feed(html_text)
    assert len(parser.scripts) >= 1

    docs_resp = client.get("/docs")
    assert docs_resp.status_code == 200


def test_live_uvicorn_server() -> None:
    """Live server test: start uvicorn on port 8099, verify /, /health, /feed/u1, /metrics, then terminate."""
    port = 8099
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(ROOT_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        base_url = f"http://127.0.0.1:{port}"
        deadline = time.time() + 20.0
        ready = False
        while time.time() < deadline:
            if proc.poll() is not None:
                stdout, stderr = proc.communicate(timeout=2)
                pytest.fail(f"Uvicorn exited prematurely ({proc.returncode}):\nSTDOUT:{stdout}\nSTDERR:{stderr}")
            try:
                r = httpx.get(f"{base_url}/health", timeout=1.0)
                if r.status_code == 200:
                    ready = True
                    break
            except httpx.HTTPError:
                time.sleep(0.3)

        assert ready, "Live uvicorn server did not become ready within 20s"

        r_home = httpx.get(f"{base_url}/", timeout=5.0)
        assert r_home.status_code == 200
        assert "Smart Content Discovery" in r_home.text

        r_health = httpx.get(f"{base_url}/health", timeout=5.0)
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"
        assert r_health.json()["posts"] == 240

        r_feed = httpx.get(f"{base_url}/feed/u1", timeout=5.0)
        assert r_feed.status_code == 200
        assert r_feed.json()["count"] == 10

        r_metrics = httpx.get(f"{base_url}/metrics", timeout=5.0)
        assert r_metrics.status_code == 200
        assert r_metrics.json()["targets_met"] is True
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def _run_standalone() -> int:
    """Fallback test runner when pytest is not installed."""
    test_funcs = [
        (name, obj)
        for name, obj in globals().items()
        if name.startswith("test_") and callable(obj)
    ]
    passed = 0
    failed = 0

    @contextlib.contextmanager
    def _client_ctx():
        with TestClient(app) as test_client:
            res = test_client.post("/reset")
            assert res.status_code == 200
            try:
                yield test_client
            finally:
                test_client.post("/reset")

    for name, fn in test_funcs:
        param_spec = getattr(fn, "_parametrize", None)
        cases = (
            [(f"{name}[{val}]", {param_spec[0]: val}) for val in param_spec[1]]
            if param_spec
            else [(name, {})]
        )
        sig = inspect.signature(fn)
        needs_client = "client" in sig.parameters
        for case_name, extra_kwargs in cases:
            try:
                if needs_client:
                    with _client_ctx() as c:
                        fn(client=c, **extra_kwargs)
                else:
                    fn(**extra_kwargs)
                print(f"[PASS] {case_name}")
                passed += 1
            except Exception:
                print(f"[FAIL] {case_name}")
                traceback.print_exc()
                failed += 1

    print(f"\nSummary: {passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    if HAS_PYTEST:
        raise SystemExit(pytest.main([__file__, "-v"]))
    raise SystemExit(_run_standalone())
