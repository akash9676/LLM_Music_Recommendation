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

### Caching & rate limits

Spotify applies a **rolling rate limit** per app; on **429** responses the API may send a **`Retry-After`** header (seconds to wait). See [Rate limits](https://developer.spotify.com/documentation/web-api/concepts/rate-limits).

This project:

- **Retries** 429 / 5xx with **Retry-After** when present, then exponential backoff (`app/spotify/rate_limiter.py`).
- **Persists** data under `backend/.spotify_cache/` (gitignored) to avoid repeat calls:
  - **`library_snapshot.json`** — last liked + recently played (refreshed on each `POST /data/sync?refresh=true` or when train refetches).
  - **`artist_genres.json`** — artist id → genres; `GET /artists` only runs for **uncached** ids (403 app-wide is cached as empty so sync doesn’t retry forever).
  - **`discovery_pool.json`** — smart-shuffle candidate pool, keyed to a hash of your liked track ids + TTL.

**Query parameters**

| Call | Parameter | Default | Meaning |
|------|-----------|---------|---------|
| `POST /data/sync` | `refresh` | `true` | `true` = Spotify library fetch + invalidate discovery cache. `false` = reload last snapshot from disk only (no library API). |
| `POST /model/train` | `refresh_library` | `false` | `false` = reuse library snapshot if still **fresh** (`library_cache_ttl_seconds`, default 1h). `true` = refetch from Spotify (like sync). |

Env tuning (optional): `SPOTIFY_CACHE_DIR`, `LIBRARY_CACHE_TTL_SECONDS`, `DISCOVERY_POOL_CACHE_TTL_SECONDS` (see `app/config.py`).

## API overview

| Method | Path | Description |
|--------|------|-------------|
| GET | `/auth/login` | Start OAuth |
| GET | `/auth/callback` | OAuth callback |
| GET | `/auth/status` | Auth check |
| POST | `/data/sync` | Fetch liked + recent (or `?refresh=false` disk snapshot), fit preprocessor |
| POST | `/model/train` | Train SASRec+LoRA (`?refresh_library=true` to refetch Spotify first) |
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
