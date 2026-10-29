import sqlite3
import numpy as np
from datetime import datetime, date

DB_PATH = "attendance.db"


def conn():
    return sqlite3.connect(DB_PATH)


def init_db():
    with conn() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS persons(
            person_id TEXT PRIMARY KEY,
            name      TEXT,
            embedding BLOB
        );
        CREATE TABLE IF NOT EXISTS attendance(
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id  TEXT,
            day        TEXT,
            first_seen TEXT,
            last_seen  TEXT,
            helmet     INTEGER,
            vest       INTEGER,
            UNIQUE(person_id, day)
        );
        """)


def add_person(pid, name, emb):
    with conn() as c:
        c.execute("INSERT OR REPLACE INTO persons VALUES (?,?,?)",
                  (pid, name, emb.astype(np.float32).tobytes()))


def load_persons():
    with conn() as c:
        rows = c.execute("SELECT person_id, name, embedding FROM persons").fetchall()
    ids = [r[0] for r in rows]
    names = [r[1] for r in rows]
    if rows:
        embs = np.array([np.frombuffer(r[2], dtype=np.float32) for r in rows])
    else:
        embs = np.empty((0, 512), dtype=np.float32)
    return ids, names, embs


def mark_attendance(pid, helmet, vest):
    """One row per person per day. Creates it on first sight, updates after."""
    now = datetime.now().isoformat(timespec="seconds")
    today = date.today().isoformat()
    with conn() as c:
        c.execute("""
        INSERT INTO attendance(person_id, day, first_seen, last_seen, helmet, vest)
        VALUES (?,?,?,?,?,?)
        ON CONFLICT(person_id, day) DO UPDATE SET
            last_seen = excluded.last_seen,
            helmet    = excluded.helmet,
            vest      = excluded.vest
        """, (pid, today, now, now, int(helmet), int(vest)))


if __name__ == "__main__":
    init_db()
    print("Database ready: attendance.db")