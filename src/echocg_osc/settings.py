"""Machine-specific settings: locations of the external corpora and the Overleaf repository.

Values come from the process environment or from a ``.env`` file (the process environment
wins). The repository ships ``.env.template`` with empty values; empty strings are treated as
unset so that the template can serve as a fallback without pointing at the working directory.
"""

import os
from pathlib import Path

from pydantic import BaseModel, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_FILE_NAMES: tuple[str, ...] = (".env", ".env.template")


class DatasetPaths(BaseModel):
    """Paths of the external resources; every field is optional and may be left unset."""

    dataset_mimic_iv_echo_path: Path | None = None
    dataset_echo_view_path: Path | None = None
    dataset_cameo_path: Path | None = None
    dataset_camus_path: Path | None = None
    dataset_echoxflow_path: Path | None = None
    overleaf_repo_path: Path | None = None

    @field_validator("*", mode="before")
    @classmethod
    def _empty_is_unset(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    def require(self, field: str) -> Path:
        """Return an explicitly set path or raise a message naming the environment variable."""
        value: Path | None = getattr(self, field)
        if value is None:
            raise RuntimeError(
                f"{field.upper()} is not set: define it in the environment or in .env "
                f"(see .env.template)"
            )
        return value


def find_repo_root(start: Path | None = None) -> Path:
    """Walk up from *start* (default: this file) until a directory with ``pyproject.toml``."""
    current = (start or Path(__file__).resolve()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return Path.cwd().resolve()


def find_env_file(start: Path | None = None) -> Path | None:
    """Locate ``.env`` (or the template) in the working directory, then in the repository."""
    roots = [Path.cwd().resolve(), find_repo_root()]
    for root in roots:
        for name in ENV_FILE_NAMES:
            candidate = root / name
            if candidate.is_file():
                return candidate
    return None


class Settings(DatasetPaths, BaseSettings):
    """Runtime settings bound to ``DATASET_*`` / ``OVERLEAF_REPO_PATH`` variables."""

    model_config = SettingsConfigDict(
        env_file=None,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


def load_settings(env_file: Path | None = None) -> Settings:
    """Load settings from the environment and the first ``.env`` found.

    Relative paths are resolved against the directory of the ``.env`` file (normally the
    repository root) so that ``OVERLEAF_REPO_PATH=../overleaf/echocg-osc`` works from any CWD.
    """
    env_file = env_file or find_env_file()
    kwargs: dict[str, object] = {}
    if env_file is not None:
        kwargs["_env_file"] = env_file
    settings = Settings(**kwargs)
    base = env_file.resolve().parent if env_file is not None else Path.cwd()
    for field in DatasetPaths.model_fields:
        value: Path | None = getattr(settings, field)
        if value is not None:
            value = value.expanduser()
            setattr(settings, field, value if value.is_absolute() else (base / value).resolve())
    return settings


def describe_environment(settings: Settings) -> dict[str, str | None]:
    """Return the settings as strings, with ``~`` kept readable (for logs)."""
    out: dict[str, str | None] = {}
    for field in DatasetPaths.model_fields:
        value: Path | None = getattr(settings, field)
        out[field.upper()] = str(value).replace(os.path.expanduser("~"), "~") if value else None
    return out
