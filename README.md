# Spotify Music Recommendation (SASRec + LoRA)

FastAPI backend + vanilla JS frontend. Uses the Spotify Web API (OAuth 2.0) for library, history, and playback. **Audio-features and recommendations endpoints are not used** (restricted for new Spotify apps); Smart Shuffle uses **hybrid similarity** (SASRec item embeddings + metadata vectors from genres, popularity, duration, release year).

## Setup

1. Create a [Spotify Developer](https://developer.spotify.com/dashboard) app.
2. Add redirect URI: `http://127.0.0.1:8000/auth/callback` (or match your `.env`).
3. Copy `backend/.env.example` to `backend/.env` and set `SPOTIFY_CLIENT_ID`, `SPOTIFY_CLIENT_SECRET`, `SPOTIFY_REDIRECT_URI`, and `SECRET_KEY`.

```bash
cd backend
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 — **Connect Spotify**, then **Sync library**, **Train model**, and use **Shuffle** / **Smart Shuffle** recommendations. Playback control requires an **active Spotify device** (Premium).

### `GET /artists` returns 403 (Forbidden)

Some Spotify apps (especially newer/restricted ones) return **403** on `GET /artists` for **both** Client Credentials and the user token. The app **tries Client Credentials first**, then the user token; if the **first batch** gets 403 from both, it **stops immediately** (one log line) so you don’t spam the API or hit rate limits. **Sync still succeeds** with empty genres; recommendations use popularity, duration, and release year only.

To **never** call `GET /artists`, set in `backend/.env`: `SKIP_ARTIST_GENRE_FETCH=1` (or `skip_artist_genre_fetch=true`).

## API overview

| Method | Path | Description |
|--------|------|-------------|
| GET | `/auth/login` | Start OAuth |
| GET | `/auth/callback` | OAuth callback |
| GET | `/auth/status` | Auth check |
| POST | `/data/sync` | Fetch liked + recent, fit preprocessor |
| POST | `/model/train` | Collect data, fit preprocessor, train SASRec+LoRA |
| POST | `/model/evaluate` | NDCG@10, Hit Rate@10, diversity |
| GET | `/recommend/shuffle` | Random from liked (session dedup) |
| GET | `/recommend/smart-shuffle` | 2 liked + 1 discovery per batch |
| POST | `/recommend/session/mode?mode=...` | `shuffle` or `smart_shuffle` |
| POST | `/playback/play` | Body `{"spotify_id":"..."}` optional |
| POST | `/playback/pause` | Pause |
| POST | `/playback/next` | Next |
| POST | `/playback/previous` | Previous |
| GET | `/playback/state` | Current playback |

## Project layout

- `backend/app` — FastAPI, Spotify client, SASRec, LoRA, recommenders, metrics
- `frontend` — `index.html`, `css/styles.css`, `js/app.js`
