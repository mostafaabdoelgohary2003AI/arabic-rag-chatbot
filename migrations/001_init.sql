CREATE TABLE IF NOT EXISTS chat_log (
    id SERIAL PRIMARY KEY,
    ts BIGINT NOT NULL,
    question TEXT,
    answer TEXT,
    sources TEXT
);
