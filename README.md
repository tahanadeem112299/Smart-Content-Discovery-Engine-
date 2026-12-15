# Smart Content Discovery Engine (NEXATHON 2026)

Built for random users, like TikTok or Instagram:

- Any user id works. A new id gets a cold-start feed (popular, fresh, diverse) and the user is created on the spot.
- Interests in any form: `{"cricket": 0.9}`, `["cricket", "ai"]`, `"cricket, ai"`, everyday words (`football`, `programming`, `bitcoin`) and typos (`crikcet`).
- Like, share, save, view and skip change the post's live counters and the user's taste.
- Trending is never set by hand: tags trend automatically from the last 30 minutes of engagement.
- `POST /simulate` makes random users interact and random posts appear, so stats and trends move live.
- Judges can bring their own posts with `POST /posts` or `POST /posts/bulk`, even with tags the system has never seen.
- `/metrics` is evaluated on 40 random users with hidden tastes, not on fixed demo users.

Key endpoints: `GET /feed/{any_id}?interests=cricket,ai`, `GET /feed?user_id=...`, `POST /interact`,
`POST /users`, `PUT /users/{id}/interests`, `GET /trending`, `POST /simulate`, `POST /posts`, `GET /metrics`.

Personalised "For You" feed: FastAPI backend, MiniLM embeddings, scoring + diversity, live adaptation, insights dashboard, offline evaluation.

## Run locally

```
pip install -r requirements.txt
uvicorn main:app --port 8000
```

Open http://localhost:8000 (dashboard) and http://localhost:8000/docs (API).

## Step 1 (once): make the ML embeddings file

The server reads saved MiniLM vectors, so it needs no PyTorch and fits free hosting (256 to 512 MB RAM).
Run this once on your laptop or in Google Colab, then commit `embeddings.npz`:

```
pip install -r requirements-ml.txt
python precompute_embeddings.py
```

Without `embeddings.npz` the engine still works in tag mode. `/health` shows which one is active:
`embedding_source` is `precomputed`, `live-model` or `tags`.

If you edit `data.py` (posts or titles), run the script again, otherwise the engine falls back to tag mode.

## Evaluate

```
python evaluate.py
```

Prints Precision@10, Hit Rate@10 and NDCG@10 against the popularity baseline. The same numbers are at `/metrics`.

## Tests

```
pip install -r requirements-dev.txt
python -m pytest tests/test_all.py -q
```

## Deploy

Any host that runs a Dockerfile or a Python web service works.

- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
- Docker: the included Dockerfile reads `PORT` (default 8000).

Free hosts sleep when idle, so open the link 2 to 3 minutes before the demo.

Backup from your own laptop (no account needed):

```
uvicorn main:app --port 8000
cloudflared tunnel --url http://localhost:8000
```
