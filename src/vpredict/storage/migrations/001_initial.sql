CREATE TABLE teams (
    source TEXT NOT NULL,
    source_id TEXT NOT NULL,
    name TEXT NOT NULL,
    PRIMARY KEY (source, source_id)
);
CREATE TABLE players (
    source TEXT NOT NULL,
    source_id TEXT NOT NULL,
    name TEXT NOT NULL,
    PRIMARY KEY (source, source_id)
);
CREATE TABLE events (
    source TEXT NOT NULL,
    source_id TEXT NOT NULL,
    name TEXT NOT NULL,
    PRIMARY KEY (source, source_id)
);
CREATE TABLE matches (
    id INTEGER PRIMARY KEY,
    source TEXT NOT NULL,
    source_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    team_a_id TEXT NOT NULL,
    team_b_id TEXT NOT NULL,
    best_of INTEGER NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    available_at TEXT NOT NULL,
    collected_at TEXT NOT NULL,
    stage TEXT,
    patch TEXT,
    UNIQUE (source, source_id),
    FOREIGN KEY (source, event_id) REFERENCES events (source, source_id),
    FOREIGN KEY (source, team_a_id) REFERENCES teams (source, source_id),
    FOREIGN KEY (source, team_b_id) REFERENCES teams (source, source_id)
);
CREATE INDEX matches_available_at ON matches (available_at);
CREATE TABLE maps (
    id INTEGER PRIMARY KEY,
    match_id INTEGER NOT NULL REFERENCES matches (id) ON DELETE CASCADE,
    number INTEGER NOT NULL,
    map_name TEXT NOT NULL,
    score_a INTEGER NOT NULL,
    score_b INTEGER NOT NULL,
    picked_by TEXT,
    attack_a INTEGER,
    defense_a INTEGER,
    attack_b INTEGER,
    defense_b INTEGER,
    UNIQUE (match_id, number)
);
CREATE TABLE player_map_stats (
    map_id INTEGER NOT NULL REFERENCES maps (id) ON DELETE CASCADE,
    source TEXT NOT NULL,
    player_id TEXT NOT NULL,
    team_id TEXT NOT NULL,
    agent TEXT,
    rating REAL,
    acs REAL,
    adr REAL,
    kast REAL,
    kills INTEGER,
    deaths INTEGER,
    assists INTEGER,
    first_kills INTEGER,
    first_deaths INTEGER,
    headshot_pct REAL,
    PRIMARY KEY (map_id, player_id),
    FOREIGN KEY (source, player_id) REFERENCES players (source, source_id)
);
CREATE TABLE vetoes (
    match_id INTEGER NOT NULL REFERENCES matches (id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    action TEXT NOT NULL CHECK (action IN ('ban', 'pick', 'decider')),
    map_name TEXT NOT NULL,
    team_id TEXT,
    PRIMARY KEY (match_id, position)
);
