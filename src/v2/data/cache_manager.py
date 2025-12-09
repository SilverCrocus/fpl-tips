"""
Cache Manager

Handles caching of API responses and computed data with TTL support.
Uses SQLite for persistent storage and in-memory cache for hot data.
"""

import json
import sqlite3
import hashlib
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union
from dataclasses import dataclass
import logging
import pickle

logger = logging.getLogger(__name__)


@dataclass
class CacheEntry:
    """A single cache entry."""
    key: str
    value: Any
    created_at: float
    ttl_seconds: int
    hit_count: int = 0


class CacheManager:
    """
    Multi-tier cache manager.

    Tiers:
    1. In-memory LRU cache (hot data)
    2. SQLite persistent cache (cold data)

    Features:
    - TTL-based expiration
    - Namespace support for different data types
    - Automatic cleanup of expired entries
    """

    DEFAULT_TTL = 24 * 60 * 60  # 24 hours

    # Namespace-specific TTLs
    NAMESPACE_TTLS = {
        'fpl_api': 6 * 60 * 60,  # 6 hours - FPL data updates frequently
        'odds_api': 1 * 60 * 60,  # 1 hour - odds change frequently
        'model': 7 * 24 * 60 * 60,  # 7 days - model artifacts
        'simulation': 30 * 60,  # 30 minutes - simulation results
        'fixtures': 24 * 60 * 60,  # 24 hours - fixture data
    }

    def __init__(
        self,
        cache_dir: Optional[Union[str, Path]] = None,
        max_memory_entries: int = 1000,
    ):
        """
        Initialize cache manager.

        Args:
            cache_dir: Directory for SQLite cache (default: ./cache)
            max_memory_entries: Max entries in memory cache
        """
        self.cache_dir = Path(cache_dir or "cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.db_path = self.cache_dir / "v2_cache.db"
        self.max_memory_entries = max_memory_entries

        # In-memory cache
        self._memory_cache: Dict[str, CacheEntry] = {}

        # Initialize SQLite
        self._init_db()

    def _init_db(self):
        """Initialize SQLite database schema."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cache (
                    key TEXT PRIMARY KEY,
                    namespace TEXT,
                    value BLOB,
                    created_at REAL,
                    ttl_seconds INTEGER,
                    hit_count INTEGER DEFAULT 0
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_namespace ON cache(namespace)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_created_at ON cache(created_at)")
            conn.commit()

    def _make_key(self, namespace: str, key: str) -> str:
        """Create namespaced cache key."""
        return f"{namespace}:{key}"

    def _hash_key(self, data: Any) -> str:
        """Create hash from arbitrary data for cache key."""
        if isinstance(data, str):
            content = data
        else:
            content = json.dumps(data, sort_keys=True, default=str)
        return hashlib.md5(content.encode()).hexdigest()

    def get(
        self,
        namespace: str,
        key: str,
        default: Any = None,
    ) -> Any:
        """
        Get value from cache.

        Args:
            namespace: Cache namespace (e.g., 'fpl_api', 'odds_api')
            key: Cache key
            default: Default value if not found or expired

        Returns:
            Cached value or default
        """
        full_key = self._make_key(namespace, key)

        # Check memory cache first
        if full_key in self._memory_cache:
            entry = self._memory_cache[full_key]
            if not self._is_expired(entry):
                entry.hit_count += 1
                return entry.value
            else:
                del self._memory_cache[full_key]

        # Check SQLite cache
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT value, created_at, ttl_seconds FROM cache WHERE key = ?",
                (full_key,)
            )
            row = cursor.fetchone()

            if row:
                value_blob, created_at, ttl = row
                if time.time() - created_at < ttl:
                    value = pickle.loads(value_blob)

                    # Promote to memory cache
                    self._memory_cache[full_key] = CacheEntry(
                        key=full_key,
                        value=value,
                        created_at=created_at,
                        ttl_seconds=ttl,
                        hit_count=1,
                    )
                    self._evict_memory_if_needed()

                    # Update hit count
                    conn.execute(
                        "UPDATE cache SET hit_count = hit_count + 1 WHERE key = ?",
                        (full_key,)
                    )
                    conn.commit()

                    return value
                else:
                    # Expired - clean up
                    conn.execute("DELETE FROM cache WHERE key = ?", (full_key,))
                    conn.commit()

        return default

    def set(
        self,
        namespace: str,
        key: str,
        value: Any,
        ttl_seconds: Optional[int] = None,
    ):
        """
        Set value in cache.

        Args:
            namespace: Cache namespace
            key: Cache key
            value: Value to cache
            ttl_seconds: TTL override (uses namespace default if not provided)
        """
        full_key = self._make_key(namespace, key)

        if ttl_seconds is None:
            ttl_seconds = self.NAMESPACE_TTLS.get(namespace, self.DEFAULT_TTL)

        now = time.time()

        # Set in memory cache
        entry = CacheEntry(
            key=full_key,
            value=value,
            created_at=now,
            ttl_seconds=ttl_seconds,
        )
        self._memory_cache[full_key] = entry
        self._evict_memory_if_needed()

        # Set in SQLite cache
        value_blob = pickle.dumps(value)

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO cache (key, namespace, value, created_at, ttl_seconds, hit_count)
                VALUES (?, ?, ?, ?, ?, 0)
            """, (full_key, namespace, value_blob, now, ttl_seconds))
            conn.commit()

        logger.debug(f"Cached {full_key} with TTL {ttl_seconds}s")

    def delete(self, namespace: str, key: str):
        """Delete a cache entry."""
        full_key = self._make_key(namespace, key)

        if full_key in self._memory_cache:
            del self._memory_cache[full_key]

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM cache WHERE key = ?", (full_key,))
            conn.commit()

    def clear_namespace(self, namespace: str):
        """Clear all entries in a namespace."""
        # Clear from memory
        keys_to_delete = [
            k for k in self._memory_cache.keys()
            if k.startswith(f"{namespace}:")
        ]
        for k in keys_to_delete:
            del self._memory_cache[k]

        # Clear from SQLite
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM cache WHERE namespace = ?", (namespace,))
            conn.commit()

        logger.info(f"Cleared cache namespace: {namespace}")

    def clear_all(self):
        """Clear entire cache."""
        self._memory_cache.clear()

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM cache")
            conn.commit()

        logger.info("Cleared all cache")

    def cleanup_expired(self) -> int:
        """
        Remove all expired entries.

        Returns:
            Number of entries removed
        """
        now = time.time()
        removed = 0

        # Clean memory cache
        expired_keys = [
            k for k, v in self._memory_cache.items()
            if self._is_expired(v)
        ]
        for k in expired_keys:
            del self._memory_cache[k]
            removed += 1

        # Clean SQLite cache
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "DELETE FROM cache WHERE created_at + ttl_seconds < ?",
                (now,)
            )
            removed += cursor.rowcount
            conn.commit()

        if removed > 0:
            logger.info(f"Cleaned up {removed} expired cache entries")

        return removed

    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                SELECT namespace, COUNT(*) as count, SUM(hit_count) as hits
                FROM cache
                GROUP BY namespace
            """)
            namespace_stats = {
                row[0]: {'count': row[1], 'hits': row[2]}
                for row in cursor.fetchall()
            }

            cursor = conn.execute("SELECT COUNT(*) FROM cache")
            total_entries = cursor.fetchone()[0]

        return {
            'memory_entries': len(self._memory_cache),
            'disk_entries': total_entries,
            'namespaces': namespace_stats,
        }

    def _is_expired(self, entry: CacheEntry) -> bool:
        """Check if cache entry is expired."""
        return time.time() - entry.created_at >= entry.ttl_seconds

    def _evict_memory_if_needed(self):
        """Evict least recently used entries if memory cache is full."""
        while len(self._memory_cache) > self.max_memory_entries:
            # Find entry with lowest hit count
            min_key = min(
                self._memory_cache.keys(),
                key=lambda k: self._memory_cache[k].hit_count
            )
            del self._memory_cache[min_key]
