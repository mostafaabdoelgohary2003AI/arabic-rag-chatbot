"""Chat + feedback store. PostgreSQL via DATABASE_URL in compose; SQLite locally."""
import os, sqlite3, time

SQLITE_PATH = os.environ.get("APP_DB", "data/app.db")

def get_conn():
    if os.environ.get("DATABASE_URL"):
        import psycopg2
        return psycopg2.connect(os.environ["DATABASE_URL"])
    return sqlite3.connect(SQLITE_PATH)

def run_migrations(path=None):
    if path is None:
        path = "migrations/001_init.sql" if os.environ.get("DATABASE_URL") else "migrations/001_init.sqlite.sql"
    with open(path) as f:
        sql = f.read()
    conn = get_conn(); cur = conn.cursor()
    for stmt in [s.strip() for s in sql.split(";") if s.strip()]:
        cur.execute(stmt)
    conn.commit(); conn.close()

def log_chat(question, answer, sources):
    conn = get_conn(); cur = conn.cursor()
    q = ("INSERT INTO chat_log (ts, question, answer, sources) VALUES (%s, %s, %s, %s)"
         if os.environ.get("DATABASE_URL") else
         "INSERT INTO chat_log (ts, question, answer, sources) VALUES (?, ?, ?, ?)")
    cur.execute(q, (int(time.time()), question, answer, json.dumps(sources)))
    conn.commit(); conn.close()

import json

def history(limit=50):
    conn = get_conn(); cur = conn.cursor()
    q = ("SELECT ts, question, answer, sources FROM chat_log ORDER BY id DESC LIMIT %s"
         if os.environ.get("DATABASE_URL") else
         "SELECT ts, question, answer, sources FROM chat_log ORDER BY id DESC LIMIT ?")
    cur.execute(q, (limit,))
    rows = cur.fetchall(); conn.close()
    return [{"ts": r[0], "question": r[1], "answer": r[2], "sources": json.loads(r[3])} for r in rows]
