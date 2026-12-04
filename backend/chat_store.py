import json
import os
import sqlite3
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

DEFAULT_DB_PATH = os.path.join("data", "chat_history.db")
_db_lock = threading.Lock()


def get_db_path() -> str:
    return os.getenv("CHAT_DB_PATH", DEFAULT_DB_PATH).strip() or DEFAULT_DB_PATH


def _now_ms() -> int:
    return int(time.time() * 1000)


def _connect() -> sqlite3.Connection:
    db_path = get_db_path()
    parent = os.path.dirname(os.path.abspath(db_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


def init_db() -> None:
    """Creates conversations and messages tables if they do not exist."""
    with _db_lock:
        with _connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    thinking TEXT,
                    steps_json TEXT,
                    metadata_json TEXT,
                    error TEXT,
                    timestamp INTEGER NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conv_ts
                    ON messages (conversation_id, timestamp);

                CREATE INDEX IF NOT EXISTS idx_conversations_updated
                    ON conversations (updated_at DESC);
                """
            )


def _auto_title(text: str, max_len: int = 60) -> str:
    cleaned = " ".join((text or "").split()).strip()
    if not cleaned:
        return "New Chat"
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1].rstrip() + "…"


def _row_to_message(row: sqlite3.Row) -> Dict[str, Any]:
    msg: Dict[str, Any] = {
        "id": row["id"],
        "role": row["role"],
        "content": row["content"],
        "timestamp": row["timestamp"],
    }
    if row["thinking"]:
        msg["thinking"] = row["thinking"]
    if row["steps_json"]:
        try:
            msg["steps"] = json.loads(row["steps_json"])
        except json.JSONDecodeError:
            msg["steps"] = []
    if row["metadata_json"]:
        try:
            msg["metadata"] = json.loads(row["metadata_json"])
        except json.JSONDecodeError:
            pass
    if row["error"]:
        msg["error"] = row["error"]
    return msg


def list_conversations() -> List[Dict[str, Any]]:
    """Lists all conversations ordered by most recently updated."""
    with _db_lock:
        with _connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    c.id,
                    c.title,
                    c.created_at,
                    c.updated_at,
                    COUNT(m.id) AS message_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                GROUP BY c.id
                ORDER BY c.updated_at DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]


def create_conversation(
    title: str = "New Chat",
    conversation_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Creates a new conversation record."""
    conv_id = conversation_id or str(uuid.uuid4())
    clean_title = " ".join((title or "").split()).strip() or "New Chat"
    now = _now_ms()
    with _db_lock:
        with _connect() as conn:
            conn.execute(
                """
                INSERT INTO conversations (id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (conv_id, clean_title, now, now),
            )
    return {
        "id": conv_id,
        "title": clean_title,
        "created_at": now,
        "updated_at": now,
        "message_count": 0,
    }


def get_conversation(conversation_id: str) -> Optional[Dict[str, Any]]:
    """Fetches a single conversation along with its ordered messages."""
    with _db_lock:
        with _connect() as conn:
            conv = conn.execute(
                "SELECT id, title, created_at, updated_at FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
            if not conv:
                return None
            msg_rows = conn.execute(
                """
                SELECT id, role, content, thinking, steps_json, metadata_json, error, timestamp
                FROM messages
                WHERE conversation_id = ?
                ORDER BY timestamp ASC, rowid ASC
                """,
                (conversation_id,),
            ).fetchall()
            return {
                "id": conv["id"],
                "title": conv["title"],
                "created_at": conv["created_at"],
                "updated_at": conv["updated_at"],
                "messages": [_row_to_message(r) for r in msg_rows],
            }


def rename_conversation(conversation_id: str, title: str) -> Optional[Dict[str, Any]]:
    """Renames an existing conversation."""
    clean_title = " ".join((title or "").split()).strip()
    if not clean_title:
        return None
    now = _now_ms()
    with _db_lock:
        with _connect() as conn:
            cur = conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (clean_title, now, conversation_id),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute(
                """
                SELECT
                    c.id,
                    c.title,
                    c.created_at,
                    c.updated_at,
                    (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count
                FROM conversations c
                WHERE c.id = ?
                """,
                (conversation_id,),
            ).fetchone()
            return dict(row) if row else None


def delete_conversation(conversation_id: str) -> bool:
    """Deletes a conversation and cascades to its messages."""
    with _db_lock:
        with _connect() as conn:
            cur = conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
            return cur.rowcount > 0


def add_message(
    conversation_id: str,
    role: str,
    content: str,
    *,
    msg_id: Optional[str] = None,
    thinking: Optional[str] = None,
    steps: Optional[List[Dict[str, Any]]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    error: Optional[str] = None,
    timestamp: Optional[int] = None,
) -> Dict[str, Any]:
    """Appends a message to a conversation, creating the conversation if needed."""
    mid = msg_id or f"{role}-{uuid.uuid4().hex[:12]}"
    ts = timestamp if timestamp is not None else _now_ms()
    steps_json = json.dumps(steps) if steps else None
    metadata_json = json.dumps(metadata) if metadata else None

    with _db_lock:
        with _connect() as conn:
            existing = conn.execute(
                "SELECT id, title FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()

            if not existing:
                initial_title = _auto_title(content) if role == "user" else "New Chat"
                conn.execute(
                    """
                    INSERT INTO conversations (id, title, created_at, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (conversation_id, initial_title, ts, ts),
                )
            else:
                new_title = existing["title"]
                if role == "user" and (not new_title or new_title == "New Chat"):
                    new_title = _auto_title(content)
                conn.execute(
                    "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                    (new_title, ts, conversation_id),
                )

            conn.execute(
                """
                INSERT INTO messages (
                    id, conversation_id, role, content, thinking, steps_json, metadata_json, error, timestamp
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mid,
                    conversation_id,
                    role,
                    content,
                    thinking or None,
                    steps_json,
                    metadata_json,
                    error or None,
                    ts,
                ),
            )

    result: Dict[str, Any] = {
        "id": mid,
        "role": role,
        "content": content,
        "timestamp": ts,
    }
    if thinking:
        result["thinking"] = thinking
    if steps:
        result["steps"] = steps
    if metadata:
        result["metadata"] = metadata
    if error:
        result["error"] = error
    return result
