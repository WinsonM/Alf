"""SQLite 表结构。Alf 的全部记忆都在这一个文件里：好备份，能直接用 `sqlite3` 翻，搬家也只搬一个文件。"""
from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_VERSION = 1

SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS attachments (
    id          TEXT PRIMARY KEY,
    kind        TEXT NOT NULL CHECK (kind IN ('audio', 'image')),
    path        TEXT NOT NULL,
    sha256      TEXT NOT NULL,
    transcript  TEXT,
    extracted   TEXT,
    confidence  REAL,
    created_at  INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS episodes (
    id            INTEGER PRIMARY KEY,
    session_id    TEXT NOT NULL,
    role          TEXT NOT NULL CHECK (role IN ('user', 'alf')),
    kind          TEXT NOT NULL DEFAULT 'chat',
    text          TEXT NOT NULL,
    source        TEXT NOT NULL DEFAULT 'text' CHECK (source IN ('text', 'voice')),
    attachment_id TEXT REFERENCES attachments(id),
    created_at    INTEGER NOT NULL,
    channel       TEXT,
    delivered_at  INTEGER,
    send_attempts INTEGER NOT NULL DEFAULT 0,
    reply_to      INTEGER,
    quoted        TEXT
);

CREATE TABLE IF NOT EXISTS facts (
    id                 INTEGER PRIMARY KEY,
    category           TEXT NOT NULL,
    text               TEXT NOT NULL,
    valid_from         INTEGER NOT NULL,
    valid_to           INTEGER,
    superseded_by      INTEGER REFERENCES facts(id),
    recorded_at        INTEGER NOT NULL,
    source             TEXT NOT NULL DEFAULT 'text',
    source_attachment  TEXT REFERENCES attachments(id),
    source_episode     INTEGER REFERENCES episodes(id),
    confidence         REAL,
    needs_confirmation INTEGER NOT NULL DEFAULT 0,
    topic              TEXT,
    slot               TEXT,
    expires_at         INTEGER,
    aftermath          TEXT,
    quote              TEXT,
    follow_up          INTEGER NOT NULL DEFAULT 0,
    importance         INTEGER,
    touched_at         INTEGER,
    asks               INTEGER NOT NULL DEFAULT 0,
    scope              TEXT,
    ours               INTEGER NOT NULL DEFAULT 0,
    feeling            TEXT
);
CREATE INDEX IF NOT EXISTS facts_current ON facts(category) WHERE valid_to IS NULL;
CREATE INDEX IF NOT EXISTS facts_previous ON facts(superseded_by) WHERE superseded_by IS NOT NULL;

-- 共同经历仍只有一个事实编号，附带能在双方对话中核对的 Alf 原话。
CREATE TABLE IF NOT EXISTS shared_exchanges (
    fact_id     INTEGER PRIMARY KEY REFERENCES facts(id) ON DELETE CASCADE,
    alf_episode INTEGER NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
    alf_quote   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reminders (
    id                INTEGER PRIMARY KEY,
    title             TEXT NOT NULL,
    due_at            INTEGER NOT NULL,
    lead_minutes      INTEGER NOT NULL DEFAULT 0,
    notify_at         INTEGER NOT NULL,
    tz                TEXT NOT NULL,
    recurrence        TEXT,
    status            TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'done', 'cancelled')),
    notified_at       INTEGER,
    source            TEXT NOT NULL DEFAULT 'text',
    source_attachment TEXT REFERENCES attachments(id),
    source_episode    INTEGER REFERENCES episodes(id),
    created_at        INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS reminders_due ON reminders(status, notify_at);

CREATE TABLE IF NOT EXISTS vocabulary (
    term       TEXT PRIMARY KEY,
    created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS model_calls (
    id            INTEGER PRIMARY KEY,
    ts            INTEGER NOT NULL,
    purpose       TEXT NOT NULL,
    model         TEXT,
    input_tokens  INTEGER,
    output_tokens INTEGER,
    latency_ms    INTEGER NOT NULL,
    ok            INTEGER NOT NULL,
    error         TEXT,
    cached_tokens INTEGER
);

CREATE TABLE IF NOT EXISTS job_state (
    name        TEXT PRIMARY KEY,
    last_run_at INTEGER,
    ok          INTEGER,
    error       TEXT,
    result      TEXT,
    runs        INTEGER NOT NULL DEFAULT 0,
    cursor      TEXT
);

CREATE TABLE IF NOT EXISTS inbox_items (
    id          INTEGER PRIMARY KEY,
    source      TEXT NOT NULL,
    external_id TEXT NOT NULL,
    sender      TEXT,
    title       TEXT,
    snippet     TEXT,
    received_at INTEGER,
    attention   REAL,
    category    TEXT,
    notified    INTEGER NOT NULL DEFAULT 0,
    created_at  INTEGER NOT NULL,
    account     TEXT,
    body        TEXT,
    reply_to    TEXT,
    message_id  TEXT,
    refs        TEXT,
    summary     TEXT,
    deferred    TEXT,
    reminder_id INTEGER,
    tier        TEXT,
    urgency     REAL,
    reported_at INTEGER,
    episode_id  INTEGER,
    UNIQUE (source, external_id)
);

CREATE TABLE IF NOT EXISTS settings (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS proactive_log (
    id      INTEGER PRIMARY KEY,
    ts      INTEGER NOT NULL,
    outcome TEXT NOT NULL,
    kind    TEXT,
    message TEXT,
    why     TEXT,
    score   REAL
);

CREATE TABLE IF NOT EXISTS calendar_events (
    key        TEXT PRIMARY KEY,
    event_id   TEXT NOT NULL,
    title      TEXT NOT NULL,
    start_at   INTEGER NOT NULL,
    end_at     INTEGER NOT NULL,
    all_day    INTEGER NOT NULL DEFAULT 0,
    location   TEXT,
    calendar   TEXT,
    by_alf     INTEGER NOT NULL DEFAULT 0,
    alerted_at INTEGER
);

CREATE TABLE IF NOT EXISTS apple_items (
    id             INTEGER PRIMARY KEY,
    kind           TEXT NOT NULL CHECK (kind IN ('event', 'reminder')),
    external_id    TEXT NOT NULL,
    title          TEXT NOT NULL,
    start_at       INTEGER,
    end_at         INTEGER,
    all_day        INTEGER NOT NULL DEFAULT 0,
    status         TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'removed')),
    source_episode INTEGER,
    created_at     INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS email_drafts (
    id            INTEGER PRIMARY KEY,
    inbox_id      INTEGER NOT NULL REFERENCES inbox_items(id),
    account       TEXT NOT NULL,
    to_addr       TEXT NOT NULL,
    subject       TEXT NOT NULL,
    body          TEXT NOT NULL,
    status        TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'sent', 'discarded')),
    shown_episode INTEGER,
    created_at    INTEGER NOT NULL,
    sent_at       INTEGER
);

CREATE TABLE IF NOT EXISTS email_send_attempts (
    draft_id INTEGER PRIMARY KEY REFERENCES email_drafts(id)
);

CREATE TABLE IF NOT EXISTS followups (
    episode_id  INTEGER PRIMARY KEY,
    reminder_id INTEGER,
    title       TEXT NOT NULL,
    fired_at    INTEGER NOT NULL,
    asked_at    INTEGER,
    briefed_at  INTEGER,
    done        INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS feedback (
    episode_id INTEGER PRIMARY KEY,
    rating     INTEGER NOT NULL,
    source     TEXT NOT NULL,
    created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS affinity (
    id         INTEGER PRIMARY KEY,
    episode_id INTEGER NOT NULL UNIQUE REFERENCES episodes(id),
    note       TEXT NOT NULL,
    score      REAL,
    created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS mood (
    id         INTEGER PRIMARY KEY CHECK (id = 1),
    warm       REAL NOT NULL DEFAULT 0,
    tension    REAL NOT NULL DEFAULT 0,
    reason     TEXT,
    updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS examples (
    id          INTEGER PRIMARY KEY,
    area        TEXT NOT NULL,
    verdict     TEXT NOT NULL,
    about       TEXT NOT NULL,
    said        TEXT NOT NULL,
    inbox_id    INTEGER,
    target      INTEGER,
    episode_id  INTEGER,
    created_at  INTEGER NOT NULL,
    removed_at  INTEGER,
    proposed_at INTEGER,
    rule_id     INTEGER
);

CREATE TABLE IF NOT EXISTS setting_changes (
    id         INTEGER PRIMARY KEY,
    key        TEXT NOT NULL,
    old        TEXT NOT NULL,
    new        TEXT NOT NULL,
    quote      TEXT,
    episode_id INTEGER,
    created_at INTEGER NOT NULL,
    undone_at  INTEGER
);

CREATE TABLE IF NOT EXISTS rule_proposals (
    id         INTEGER PRIMARY KEY,
    text       TEXT NOT NULL,
    scope      TEXT NOT NULL,
    examples   TEXT NOT NULL,
    status     TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'accepted', 'declined', 'expired')),
    rule_id    INTEGER,
    created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS persona_notes (
    id         INTEGER PRIMARY KEY,
    text       TEXT NOT NULL,
    episode_id INTEGER,
    created_at INTEGER NOT NULL,
    removed_at INTEGER
);

CREATE TABLE IF NOT EXISTS impressions (
    id         INTEGER PRIMARY KEY,
    text       TEXT NOT NULL,
    evidence   TEXT NOT NULL DEFAULT '[]',
    days       INTEGER NOT NULL DEFAULT 1,
    status     TEXT NOT NULL DEFAULT 'current' CHECK (status IN ('current', 'withdrawn')),
    note       TEXT,
    created_at INTEGER NOT NULL,
    seen_at    INTEGER NOT NULL,
    formed_at  INTEGER,
    told_at    INTEGER
);

CREATE TABLE IF NOT EXISTS pacts (
    id         INTEGER PRIMARY KEY,
    text       TEXT NOT NULL,
    who        TEXT NOT NULL CHECK (who IN ('user', 'alf', 'both')),
    standing   INTEGER NOT NULL DEFAULT 0,
    due_at     INTEGER,
    said       TEXT,
    episode_id INTEGER,
    status     TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'kept', 'dropped', 'lapsed')),
    outcome    TEXT,
    created_at INTEGER NOT NULL,
    settled_at INTEGER,
    touched_at INTEGER,
    asks       INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS web_searches (
    id         INTEGER PRIMARY KEY,
    question   TEXT NOT NULL,
    digest     TEXT NOT NULL,
    sources    TEXT NOT NULL DEFAULT '[]',
    queries    TEXT NOT NULL DEFAULT '[]',
    episode_id INTEGER,
    created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id           INTEGER PRIMARY KEY,
    last_episode INTEGER NOT NULL,
    text         TEXT NOT NULL,
    started_at   INTEGER NOT NULL,
    ended_at     INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS embeddings (
    kind       TEXT NOT NULL,
    ref_id     INTEGER NOT NULL,
    model      TEXT NOT NULL,
    hash       TEXT NOT NULL,
    vec        BLOB NOT NULL,
    created_at INTEGER NOT NULL,
    PRIMARY KEY (kind, ref_id)
);

CREATE TABLE IF NOT EXISTS recordings (
    id          INTEGER PRIMARY KEY,
    sha256      TEXT NOT NULL UNIQUE,
    path        TEXT,
    device      TEXT,
    started_at  REAL NOT NULL,
    seconds     REAL NOT NULL,
    state       TEXT NOT NULL DEFAULT 'new' CHECK (state IN ('new', 'hearing', 'done', 'empty', 'failed')),
    speech      REAL,
    attempts    INTEGER NOT NULL DEFAULT 0,
    error       TEXT,
    received_at INTEGER NOT NULL,
    heard_at    INTEGER
);
CREATE INDEX IF NOT EXISTS recordings_todo ON recordings(state, started_at);

CREATE TABLE IF NOT EXISTS people (
    id         INTEGER PRIMARY KEY,
    name       TEXT,
    is_me      INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL,
    named_at   INTEGER,
    asked_at   INTEGER,
    asks       INTEGER NOT NULL DEFAULT 0,
    ignored    INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS voiceprints (
    id         INTEGER PRIMARY KEY,
    person_id  INTEGER NOT NULL REFERENCES people(id),
    model      TEXT NOT NULL,
    vec        BLOB NOT NULL,
    seconds    REAL NOT NULL,
    source     TEXT NOT NULL,
    ref        TEXT,
    created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS voiceprints_person ON voiceprints(person_id);

CREATE TABLE IF NOT EXISTS utterances (
    id           INTEGER PRIMARY KEY,
    recording_id INTEGER REFERENCES recordings(id),
    person_id    INTEGER REFERENCES people(id),
    started_at   REAL NOT NULL,
    ended_at     REAL NOT NULL,
    day          TEXT NOT NULL,
    text         TEXT NOT NULL,
    language     TEXT,
    voice_score  REAL,
    digested_at  INTEGER
);
CREATE INDEX IF NOT EXISTS utterances_time ON utterances(started_at);
CREATE INDEX IF NOT EXISTS utterances_day ON utterances(day);

CREATE TABLE IF NOT EXISTS heard_passages (
    id             INTEGER PRIMARY KEY,
    last_utterance INTEGER NOT NULL,
    day            TEXT NOT NULL,
    text           TEXT NOT NULL,
    started_at     REAL NOT NULL,
    ended_at       REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS heard_passages_day ON heard_passages(day);

CREATE TABLE IF NOT EXISTS day_events (
    id         INTEGER PRIMARY KEY,
    day        TEXT NOT NULL,
    kind       TEXT NOT NULL DEFAULT 'event' CHECK (kind IN ('event', 'promise')),
    text       TEXT NOT NULL,
    people     TEXT NOT NULL DEFAULT '[]',
    cites      TEXT NOT NULL DEFAULT '[]',
    quote      TEXT,
    importance INTEGER,
    started_at REAL NOT NULL,
    ended_at   REAL NOT NULL,
    created_at INTEGER NOT NULL,
    told_at    INTEGER,
    removed_at INTEGER
);
CREATE INDEX IF NOT EXISTS day_events_day ON day_events(day);

CREATE TABLE IF NOT EXISTS memory_compactions (
    id              INTEGER PRIMARY KEY,
    level           TEXT NOT NULL CHECK (level IN ('day', 'week')),
    period          TEXT NOT NULL,
    summary         TEXT NOT NULL,
    importance      INTEGER NOT NULL DEFAULT 5,
    start_at        INTEGER NOT NULL,
    end_at          INTEGER NOT NULL,
    last_episode_id INTEGER,
    recalled_count  INTEGER NOT NULL DEFAULT 0,
    faded_at        INTEGER,
    created_at      INTEGER NOT NULL,
    updated_at      INTEGER NOT NULL,
    UNIQUE (level, period)
);
CREATE INDEX IF NOT EXISTS compactions_active ON memory_compactions(level, faded_at, period);

CREATE TABLE IF NOT EXISTS skills_index (
    id             INTEGER PRIMARY KEY,
    slug           TEXT NOT NULL UNIQUE,
    title          TEXT NOT NULL,
    triggers       TEXT NOT NULL DEFAULT '[]',
    tools          TEXT NOT NULL DEFAULT '[]',
    summary        TEXT NOT NULL,
    path           TEXT NOT NULL,
    source_episode INTEGER,
    created_at     INTEGER NOT NULL,
    updated_at     INTEGER NOT NULL,
    removed_at     INTEGER
);

CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(tokens);
CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(tokens);
CREATE VIRTUAL TABLE IF NOT EXISTS inbox_fts USING fts5(tokens);
CREATE VIRTUAL TABLE IF NOT EXISTS heard_fts USING fts5(tokens);
CREATE VIRTUAL TABLE IF NOT EXISTS events_fts USING fts5(tokens);
CREATE VIRTUAL TABLE IF NOT EXISTS compactions_fts USING fts5(tokens);
CREATE VIRTUAL TABLE IF NOT EXISTS skills_fts USING fts5(tokens);
"""

# 仅针对旧版本已有文件数据库的增量补列；新建库已直接由 SCHEMA 一次性建全。
MIGRATIONS = [
    ("episodes", "channel", "TEXT"),
    ("episodes", "delivered_at", "INTEGER"),
    ("episodes", "send_attempts", "INTEGER NOT NULL DEFAULT 0"),
    ("episodes", "reply_to", "INTEGER"),
    ("episodes", "quoted", "TEXT"),
    ("model_calls", "cached_tokens", "INTEGER"),
    ("inbox_items", "account", "TEXT"),
    ("inbox_items", "body", "TEXT"),
    ("inbox_items", "reply_to", "TEXT"),
    ("inbox_items", "message_id", "TEXT"),
    ("inbox_items", "refs", "TEXT"),
    ("inbox_items", "summary", "TEXT"),
    ("inbox_items", "deferred", "TEXT"),
    ("inbox_items", "reminder_id", "INTEGER"),
    ("inbox_items", "tier", "TEXT"),
    ("inbox_items", "urgency", "REAL"),
    ("inbox_items", "reported_at", "INTEGER"),
    ("inbox_items", "episode_id", "INTEGER"),
    ("facts", "topic", "TEXT"),
    ("facts", "slot", "TEXT"),
    ("facts", "expires_at", "INTEGER"),
    ("facts", "aftermath", "TEXT"),
    ("facts", "quote", "TEXT"),
    ("facts", "follow_up", "INTEGER NOT NULL DEFAULT 0"),
    ("facts", "importance", "INTEGER"),
    ("facts", "touched_at", "INTEGER"),
    ("facts", "asks", "INTEGER NOT NULL DEFAULT 0"),
    ("facts", "scope", "TEXT"),
    ("facts", "ours", "INTEGER NOT NULL DEFAULT 0"),
    ("facts", "feeling", "TEXT"),
]

OUTBOX_INDEX = (
    "CREATE INDEX IF NOT EXISTS episodes_outbox ON episodes(channel, id)"
    " WHERE delivered_at IS NULL AND channel IS NOT NULL AND role = 'alf'"
)


def migrate(conn: sqlite3.Connection, *, is_new: bool = False) -> None:
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if not is_new and version < SCHEMA_VERSION:
        columns_by_table: dict[str, set[str]] = {}
        for table, column, ddl in MIGRATIONS:
            if table not in columns_by_table:
                columns_by_table[table] = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
            if column not in columns_by_table[table]:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")
                columns_by_table[table].add(column)
    conn.execute(OUTBOX_INDEX)
    if version < SCHEMA_VERSION:
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    conn.commit()


def connect(path: Path | str, *, check_same_thread: bool = True) -> sqlite3.Connection:
    """check_same_thread=False 只给 HTTP 服务用：它的请求跑在线程池里，调用方必须自己加锁。"""
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=check_same_thread)
    conn.row_factory = sqlite3.Row
    is_new = conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' LIMIT 1").fetchone() is None
    conn.executescript(SCHEMA)
    migrate(conn, is_new=is_new)
    return conn
