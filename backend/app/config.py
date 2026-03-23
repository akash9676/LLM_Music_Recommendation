"""Application settings loaded from environment."""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    spotify_client_id: str = ""
    spotify_client_secret: str = ""
    spotify_redirect_uri: str = "http://127.0.0.1:8000/auth/callback"

    model_hidden_size: int = 64
    model_num_layers: int = 2
    model_num_heads: int = 2
    model_inner_size: int = 256
    model_dropout: float = 0.5

    lora_rank: int = 8
    lora_alpha: float = 16.0

    max_seq_length: int = 50
    similarity_threshold: float = 0.70

    checkpoint_dir: Path = Path("./checkpoints")
    max_liked_songs: int = 2000

    secret_key: str = "dev-secret-change-in-production"

    # Max artist IDs per GET /artists request (Spotify allows up to 50; lower avoids long URLs)
    spotify_artist_id_batch_size: int = 20

    # If true, never call GET /artists (avoids log spam and rate limits when Spotify returns 403 for your app)
    skip_artist_genre_fetch: bool = False

    # Local cache for library / genres / discovery pool (fewer Web API calls; see Spotify rate limits docs)
    spotify_cache_dir: Path = Path("./.spotify_cache")
    library_cache_ttl_seconds: int = 3600
    discovery_pool_cache_ttl_seconds: int = 21_600


def get_settings() -> Settings:
    return Settings()
