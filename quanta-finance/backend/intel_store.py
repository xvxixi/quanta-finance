import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


def _resolve_db_path() -> Path:
    env_path = os.getenv("QUANTA_DB_PATH")
    if env_path:
        p = Path(env_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    # Serverless environments (e.g. Vercel) only allow writes in /tmp
    if os.getenv("VERCEL") or os.getenv("AWS_LAMBDA_FUNCTION_NAME"):
        p = Path("/tmp/quanta_offmarket_intel.db")
        return p

    base_dir = Path(__file__).resolve().parent.parent / "data"
    try:
        base_dir.mkdir(parents=True, exist_ok=True)
        return base_dir / "offmarket_intel.db"
    except OSError:
        return Path("/tmp/quanta_offmarket_intel.db")


DB_PATH = _resolve_db_path()

DEFAULT_WATCH_TARGETS = [
    {"query_key": "300750", "display_name": "宁德时代", "target_type": "stock"},
    {"query_key": "688981", "display_name": "中芯国际", "target_type": "stock"},
    {"query_key": "002594", "display_name": "比亚迪", "target_type": "stock"},
    {"query_key": "600519", "display_name": "贵州茅台", "target_type": "stock"},
]


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), timeout=15.0)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS intel_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dedup_key TEXT NOT NULL UNIQUE,
                query_key TEXT NOT NULL,
                symbol TEXT DEFAULT '',
                stock_name TEXT DEFAULT '',
                source_type TEXT NOT NULL,
                source_platform TEXT NOT NULL,
                author TEXT DEFAULT '',
                title TEXT NOT NULL,
                raw_text TEXT DEFAULT '',
                clean_text TEXT DEFAULT '',
                clean_tags TEXT DEFAULT '[]',
                url TEXT DEFAULT '',
                published_at TEXT DEFAULT '',
                fetched_at TEXT NOT NULL,
                clicks INTEGER DEFAULT 0,
                comments INTEGER DEFAULT 0,
                rating TEXT DEFAULT '',
                relevance_score REAL DEFAULT 0.0,
                heat_score REAL DEFAULT 0.0,
                extra_json TEXT DEFAULT '{}'
            );

            CREATE INDEX IF NOT EXISTS idx_intel_query ON intel_items(query_key);
            CREATE INDEX IF NOT EXISTS idx_intel_symbol ON intel_items(symbol);
            CREATE INDEX IF NOT EXISTS idx_intel_source ON intel_items(source_type);
            CREATE INDEX IF NOT EXISTS idx_intel_pub ON intel_items(published_at DESC);

            CREATE TABLE IF NOT EXISTS crawl_jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query_key TEXT NOT NULL,
                trigger_type TEXT NOT NULL,
                sources_used TEXT NOT NULL,
                raw_count INTEGER DEFAULT 0,
                clean_count INTEGER DEFAULT 0,
                saved_count INTEGER DEFAULT 0,
                dedup_dropped INTEGER DEFAULT 0,
                duration_ms INTEGER DEFAULT 0,
                status TEXT NOT NULL,
                message TEXT DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS watched_targets (
                query_key TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                target_type TEXT NOT NULL DEFAULT 'stock',
                enabled INTEGER NOT NULL DEFAULT 1,
                last_crawled_at TEXT DEFAULT '',
                created_at TEXT NOT NULL
            );
            """
        )

        # Seed default scheduled targets if empty
        cur = conn.execute("SELECT COUNT(1) AS cnt FROM watched_targets")
        if cur.fetchone()["cnt"] == 0:
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            for t in DEFAULT_WATCH_TARGETS:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO watched_targets
                        (query_key, display_name, target_type, enabled, created_at)
                    VALUES (?, ?, ?, 1, ?)
                    """,
                    (t["query_key"], t["display_name"], t["target_type"], now),
                )
        conn.commit()


def upsert_intel_items(items: List[Dict[str, Any]]) -> Dict[str, int]:
    """Insert or update structured off-market items; returns inserted/updated counts."""
    if not items:
        return {"inserted": 0, "updated": 0}

    inserted = 0
    updated = 0
    with _connect() as conn:
        for item in items:
            exists = conn.execute(
                "SELECT id, published_at, extra_json FROM intel_items WHERE dedup_key = ?", (item["dedup_key"],)
            ).fetchone()
            tags_json = json.dumps(item.get("clean_tags", []), ensure_ascii=False)
            inc_extra = dict(item.get("extra", {}) or {})
            extra_json = json.dumps(inc_extra, ensure_ascii=False)

            if exists:
                old_pub = str(exists["published_at"] or "").strip()
                new_pub = str(item.get("published_at") or "").strip()
                # Upgrade stored timestamp if old was missing, date-only, or truncated to 00:00:00 while new has real HH:MM
                old_is_weak = (not old_pub) or len(old_pub) <= 10 or old_pub.endswith("00:00:00")
                new_is_exact = len(new_pub) >= 16 and not new_pub.endswith("00:00:00")
                chosen_pub = new_pub if (new_is_exact and (old_is_weak or new_pub != old_pub)) else (old_pub or new_pub)
                try:
                    merged_extra = json.loads(exists["extra_json"] or "{}")
                except Exception:
                    merged_extra = {}
                merged_extra.update(inc_extra)
                merged_extra_json = json.dumps(merged_extra, ensure_ascii=False)

                conn.execute(
                    """
                    UPDATE intel_items
                    SET query_key = CASE WHEN query_key = '' THEN ? ELSE query_key END,
                        published_at = ?,
                        extra_json = ?,
                        clicks = MAX(clicks, ?),
                        comments = MAX(comments, ?),
                        relevance_score = MAX(relevance_score, ?),
                        heat_score = MAX(heat_score, ?),
                        fetched_at = ?
                    WHERE dedup_key = ?
                    """,
                    (
                        item.get("query_key", ""),
                        chosen_pub,
                        merged_extra_json,
                        int(item.get("clicks", 0)),
                        int(item.get("comments", 0)),
                        float(item.get("relevance_score", 0.0)),
                        float(item.get("heat_score", 0.0)),
                        item.get("fetched_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                        item["dedup_key"],
                    ),
                )
                updated += 1
            else:
                conn.execute(
                    """
                    INSERT INTO intel_items (
                        dedup_key, query_key, symbol, stock_name, source_type,
                        source_platform, author, title, raw_text, clean_text,
                        clean_tags, url, published_at, fetched_at,
                        clicks, comments, rating, relevance_score, heat_score, extra_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item["dedup_key"],
                        item.get("query_key", ""),
                        item.get("symbol", ""),
                        item.get("stock_name", ""),
                        item.get("source_type", "news"),
                        item.get("source_platform", ""),
                        item.get("author", ""),
                        item.get("title", ""),
                        item.get("raw_text", ""),
                        item.get("clean_text", ""),
                        tags_json,
                        item.get("url", ""),
                        item.get("published_at", ""),
                        item.get("fetched_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                        int(item.get("clicks", 0)),
                        int(item.get("comments", 0)),
                        item.get("rating", ""),
                        float(item.get("relevance_score", 0.0)),
                        float(item.get("heat_score", 0.0)),
                        extra_json,
                    ),
                )
                inserted += 1
        conn.commit()
    return {"inserted": inserted, "updated": updated}


def record_crawl_job(
    query_key: str,
    trigger_type: str,
    sources_used: List[str],
    raw_count: int,
    clean_count: int,
    saved_count: int,
    dedup_dropped: int,
    duration_ms: int,
    status: str = "ok",
    message: str = "",
) -> int:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO crawl_jobs (
                query_key, trigger_type, sources_used, raw_count, clean_count,
                saved_count, dedup_dropped, duration_ms, status, message, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                query_key,
                trigger_type,
                json.dumps(sources_used, ensure_ascii=False),
                raw_count,
                clean_count,
                saved_count,
                dedup_dropped,
                duration_ms,
                status,
                message,
                now,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def _row_to_item(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    try:
        d["clean_tags"] = json.loads(d.get("clean_tags") or "[]")
    except Exception:
        d["clean_tags"] = []
    try:
        d["extra"] = json.loads(d.get("extra_json") or "{}")
    except Exception:
        d["extra"] = {}
    d.pop("extra_json", None)
    return d


def query_intel_items(
    query_key: str = "",
    symbol: str = "",
    source_type: str = "all",
    sort_by: str = "relevance",
    limit: int = 60,
) -> List[Dict[str, Any]]:
    clauses = []
    params: List[Any] = []

    if query_key or symbol:
        sub = []
        if query_key:
            sub.append("query_key = ?")
            params.append(query_key)
            sub.append("title LIKE ?")
            params.append(f"%{query_key}%")
            sub.append("clean_text LIKE ?")
            params.append(f"%{query_key}%")
        if symbol:
            code6 = symbol[-6:] if len(symbol) >= 6 else symbol
            sub.append("symbol = ?")
            params.append(symbol)
            sub.append("query_key = ?")
            params.append(code6)
        clauses.append("(" + " OR ".join(sub) + ")")

    if source_type and source_type != "all":
        clauses.append("source_type = ?")
        params.append(source_type)

    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""

    order_map = {
        "relevance": "relevance_score DESC, published_at DESC",
        "heat": "heat_score DESC, clicks DESC, published_at DESC",
        "time": "published_at DESC, fetched_at DESC",
    }
    order_sql = order_map.get(sort_by, order_map["relevance"])

    sql = f"SELECT * FROM intel_items {where_sql} ORDER BY {order_sql} LIMIT ?"
    params.append(limit)

    with _connect() as conn:
        rows = conn.execute(sql, params).fetchall()
        return [_row_to_item(r) for r in rows]


def get_storage_stats() -> Dict[str, Any]:
    with _connect() as conn:
        total = conn.execute("SELECT COUNT(1) AS cnt FROM intel_items").fetchone()["cnt"]
        by_source_rows = conn.execute(
            "SELECT source_type, COUNT(1) AS cnt FROM intel_items GROUP BY source_type"
        ).fetchall()
        by_source = {r["source_type"]: r["cnt"] for r in by_source_rows}

        recent_jobs = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM crawl_jobs ORDER BY id DESC LIMIT 12"
            ).fetchall()
        ]
        for j in recent_jobs:
            try:
                j["sources_used"] = json.loads(j.get("sources_used") or "[]")
            except Exception:
                j["sources_used"] = []

        total_dedup = conn.execute(
            "SELECT COALESCE(SUM(dedup_dropped), 0) AS s FROM crawl_jobs"
        ).fetchone()["s"]

        return {
            "db_path": str(DB_PATH),
            "total_items": total,
            "by_source": by_source,
            "total_dedup_dropped": int(total_dedup),
            "recent_jobs": recent_jobs,
        }


def list_watched_targets() -> List[Dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM watched_targets ORDER BY created_at ASC"
        ).fetchall()
        return [dict(r) for r in rows]


def add_watched_target(query_key: str, display_name: str, target_type: str = "stock") -> Dict[str, Any]:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    qk = query_key.strip()
    dn = (display_name or qk).strip()
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO watched_targets (query_key, display_name, target_type, enabled, created_at)
            VALUES (?, ?, ?, 1, ?)
            ON CONFLICT(query_key) DO UPDATE SET
                display_name = excluded.display_name,
                target_type = excluded.target_type,
                enabled = 1
            """,
            (qk, dn, target_type, now),
        )
        conn.commit()
    return {"query_key": qk, "display_name": dn, "target_type": target_type, "enabled": 1}


def remove_watched_target(query_key: str) -> bool:
    with _connect() as conn:
        cur = conn.execute("DELETE FROM watched_targets WHERE query_key = ?", (query_key.strip(),))
        conn.commit()
        return cur.rowcount > 0


def mark_target_crawled(query_key: str) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _connect() as conn:
        conn.execute(
            "UPDATE watched_targets SET last_crawled_at = ? WHERE query_key = ?",
            (now, query_key.strip()),
        )
        conn.commit()
