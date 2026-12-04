"""Motion and person events for each fetched clip, from Home Assistant's recorder.

Writes <clips>/events.json: per clip its file, start, duration, and the motion
and person state changes as seconds into the clip (what HA saw, so the
camera's push delay is included). Reads the SQLite recorder read-only.

    python tools/events.py <clips dir> <home-assistant_v2.db> <motion entity> <person entity>
"""

from __future__ import annotations

from datetime import datetime
import json
import os
import sqlite3
import sys
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Europe/Oslo")  # the camera names its recordings in local time


def _changes(db: sqlite3.Connection, entity: str, start: float, end: float) -> list[tuple[float, str]]:
    rows = db.execute(
        # last_changed_ts is NULL when it equals last_updated_ts
        """select coalesce(s.last_changed_ts, s.last_updated_ts) t, s.state
           from states s join states_meta m on m.metadata_id = s.metadata_id
           where m.entity_id = ? and coalesce(s.last_changed_ts, s.last_updated_ts) between ? and ?
           order by t""",
        (entity, start, end),
    ).fetchall()
    return [(float(t), s) for t, s in rows if s in ("on", "off")]


def main(clips: str, db_path: str, motion: str, person: str) -> None:
    clips_meta = json.load(open(os.path.join(clips, "clips.json")))
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    out = []
    for c in clips_meta:
        t0 = datetime.fromisoformat(c["start"]).replace(tzinfo=TZ).timestamp()
        t1 = t0 + c["duration_s"]
        rel = lambda ent: [(round(t - t0, 2), s) for t, s in _changes(db, ent, t0 - 30, t1 + 5)]  # noqa: E731
        out.append({**c, "motion": rel(motion), "person": rel(person)})
        print(c["file"], "person", out[-1]["person"][:3])
    json.dump(out, open(os.path.join(clips, "events.json"), "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
