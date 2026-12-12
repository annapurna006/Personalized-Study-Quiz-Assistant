"""Tiny SQLite persistence layer: documents, learning packages and review log."""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from config import ensure_dirs, settings
from database.models import PENDING

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    name TEXT PRIMARY KEY, doc_type TEXT, pages INTEGER, chunks INTEGER,
    status TEXT, message TEXT, path TEXT, indexed_at TEXT
);
CREATE TABLE IF NOT EXISTS packages (
    id INTEGER PRIMARY KEY AUTOINCREMENT, subject TEXT, status TEXT,
    created_at TEXT, updated_at TEXT, data_json TEXT, final_json TEXT, teacher_comment TEXT
);
CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT, package_id INTEGER, decision TEXT,
    status_after TEXT, comment TEXT, created_at TEXT
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect():
    ensure_dirs()
    con = sqlite3.connect(settings.db_path)
    con.row_factory = sqlite3.Row
    try:
        con.executescript(SCHEMA)
        yield con
        con.commit()
    finally:
        con.close()


# ---------------- documents ----------------
def save_document(name, doc_type, pages, chunks, status, message="", path=""):
    with connect() as con:
        con.execute(
            "INSERT OR REPLACE INTO documents VALUES (?,?,?,?,?,?,?,?)",
            (name, doc_type, pages, chunks, status, message, str(path), _now()),
        )


def list_documents():
    with connect() as con:
        return [dict(r) for r in con.execute("SELECT * FROM documents ORDER BY doc_type DESC, name")]


def delete_document_record(name):
    with connect() as con:
        con.execute("DELETE FROM documents WHERE name=?", (name,))


# ---------------- packages ----------------
def create_package(subject: str, data: dict, status: str = PENDING) -> int:
    with connect() as con:
        cur = con.execute(
            "INSERT INTO packages (subject,status,created_at,updated_at,data_json,final_json,teacher_comment) "
            "VALUES (?,?,?,?,?,?,?)",
            (subject, status, _now(), _now(), json.dumps(data), None, ""),
        )
        return cur.lastrowid


def _row_to_package(row):
    d = dict(row)
    d["data"] = json.loads(d.pop("data_json") or "{}")
    d["final"] = json.loads(d.pop("final_json")) if d.get("final_json") else None
    return d


def get_package(package_id: int):
    with connect() as con:
        row = con.execute("SELECT * FROM packages WHERE id=?", (package_id,)).fetchone()
        return _row_to_package(row) if row else None


def list_packages(status=None):
    with connect() as con:
        if status:
            rows = con.execute("SELECT * FROM packages WHERE status=? ORDER BY id DESC", (status,)).fetchall()
        else:
            rows = con.execute("SELECT * FROM packages ORDER BY id DESC").fetchall()
        return [_row_to_package(r) for r in rows]


def update_package(package_id, data, status, final=None, comment=""):
    with connect() as con:
        con.execute(
            "UPDATE packages SET data_json=?, status=?, final_json=?, teacher_comment=?, updated_at=? WHERE id=?",
            (json.dumps(data), status, json.dumps(final) if final else None, comment, _now(), package_id),
        )


def add_review_log(package_id, decision, status_after, comment):
    with connect() as con:
        con.execute(
            "INSERT INTO reviews (package_id,decision,status_after,comment,created_at) VALUES (?,?,?,?,?)",
            (package_id, decision, status_after, comment, _now()),
        )


def list_reviews(package_id):
    with connect() as con:
        return [dict(r) for r in con.execute(
            "SELECT * FROM reviews WHERE package_id=? ORDER BY id", (package_id,))]
