"""On-disk resolution cache keyed on ``(db_query, state, brand)``.

Food queries repeat heavily across meals and users, so caching the DB resolution makes almost
every lookup after the first free. Values are the JSON-serialized ``ResolvedFood``.

The file carries ``CACHE_VERSION`` (SQLite's ``user_version``). Opening a file written under
another version drops its entries, so matches made by older resolution logic are not served.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from .types import ResolvedFood

# Bump whenever resolution results change (candidate ranking, scoring, nutrient extraction).
# Files from before versioning read as 0, SQLite's default.
# 2: entries named after a "with" part or a compound's modifier are cut
# 3: brands searched in FDC's Branded data, the brand in the key, misses cached
# 4: entries that don't name a USDA-order query's first word up front are cut
# 5: parts of a food, chains' own dishes and baby food nobody asked for are cut
# 6: skin or fat listed on its own, what a query is without, compounds made from it are cut
CACHE_VERSION = 6
_KEY_SEP = "\x1f"  # ASCII unit separator - cannot collide with spaces in queries/states
_MEMORY = ":memory:"


class ResolutionCache:
    """SQLite-backed ``Cache``. Usable as a context manager; call :meth:`close` otherwise."""

    def __init__(self, path: Path | str = _MEMORY) -> None:
        self._path = str(path)
        if self._path != _MEMORY:
            Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._path)
        (version,) = self._conn.execute("PRAGMA user_version").fetchone()
        if version != CACHE_VERSION:
            self._conn.execute("DROP TABLE IF EXISTS resolutions")
            self._conn.execute(f"PRAGMA user_version = {int(CACHE_VERSION)}")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS resolutions (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        self._conn.commit()

    @staticmethod
    def _key(db_query: str, state: str | None, brand: str | None = None) -> str:
        return f"{db_query}{_KEY_SEP}{state or ''}{_KEY_SEP}{brand or ''}"

    def get(
        self, db_query: str, state: str | None, brand: str | None = None
    ) -> ResolvedFood | None:
        row = self._conn.execute(
            "SELECT value FROM resolutions WHERE key = ?", (self._key(db_query, state, brand),)
        ).fetchone()
        return ResolvedFood.model_validate_json(row[0]) if row else None

    def set(
        self, db_query: str, state: str | None, resolved: ResolvedFood, brand: str | None = None
    ) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO resolutions (key, value) VALUES (?, ?)",
            (self._key(db_query, state, brand), resolved.model_dump_json()),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> ResolutionCache:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
