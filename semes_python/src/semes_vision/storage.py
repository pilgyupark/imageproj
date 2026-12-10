import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def record(db_path, result, source, recipe='default', image_sha=''):
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as db:
        db.execute('''CREATE TABLE IF NOT EXISTS inspections (
            id INTEGER PRIMARY KEY, created_utc TEXT, frame_id TEXT, source TEXT, recipe TEXT,
            image_sha TEXT, status TEXT, score REAL, reason TEXT, model TEXT, elapsed_ms REAL, payload TEXT)''')
        cursor = db.execute('INSERT INTO inspections VALUES (NULL,?,?,?,?,?,?,?,?,?,?,?)',
                           (datetime.now(timezone.utc).isoformat(), result.frame_id, source, recipe, image_sha,
                            result.status, result.score, result.reason, result.model, result.elapsed_ms,
                            json.dumps(result.to_dict(), ensure_ascii=False)))
        inserted = cursor.lastrowid
        db.commit()
        return inserted


def history(db_path):
    if not Path(db_path).exists():
        return pd.DataFrame()
    with closing(sqlite3.connect(db_path)) as db:
        return pd.read_sql_query('SELECT * FROM inspections ORDER BY id DESC LIMIT 1000', db)
