"""Download a camera's person recordings for replay benchmarks.

Runs inside the Home Assistant container (reolink_aio and the camera
credentials are there):

    docker exec -i <ha> python - <title> <days> <outdir> [max] [before] < tools/fetch_clips.py

`before` (local time, 2026-11-30T16:51:00) fetches the clips before that moment,
for a second set the rules were not tuned on.
"""

import asyncio
from datetime import datetime, timedelta
import json
import os
import sys

from reolink_aio.api import Host
from reolink_aio.typings import VOD_trigger


async def main(title: str, days: int, out: str, limit: int, before: datetime | None) -> None:
    entries = json.load(open("/config/.storage/core.config_entries"))["data"]["entries"]
    d = next(e for e in entries if e["domain"] == "reolink" and e["title"] == title)["data"]
    host = Host(d["host"], d["username"], d["password"], port=d["port"], use_https=d["use_https"])
    await host.get_host_data()
    os.makedirs(out, exist_ok=True)
    end = before or datetime.now()
    files = []
    # the camera answers per day
    for i in range(days):
        s, e = end - timedelta(days=i + 1), end - timedelta(days=i)
        _, vods = await host.request_vod_files(0, s, e, stream="main")
        files += [v for v in vods if v.triggers & VOD_trigger.PERSON]
    files.sort(key=lambda v: v.start_time, reverse=True)
    meta = []
    files = [v for v in files if v.start_time.replace(tzinfo=None) < end]
    for v in files[:limit]:
        name = v.start_time.strftime("%Y%m%d_%H%M%S") + ".mp4"
        path = os.path.join(out, name)
        if not os.path.exists(path):
            # HTTP download/playback is refused on the D340P; Baichuan (port 9000) works
            data = await host.baichuan.download_mp4(0, v.start_time, v.end_time, "main", "ffmpeg")
            with open(path + ".tmp", "wb") as fh:
                fh.write(data)
            os.replace(path + ".tmp", path)
        meta.append(
            {
                "file": name,
                "start": v.start_time.isoformat(),
                "duration_s": v.duration.total_seconds(),
                "triggers": str(v.triggers),
            }
        )
        print(name, round(v.duration.total_seconds()), v.triggers, flush=True)
    json.dump(meta, open(os.path.join(out, "clips.json"), "w"), indent=1)
    await host.logout()


asyncio.run(
    main(
        sys.argv[1],
        int(sys.argv[2]),
        sys.argv[3],
        int(sys.argv[4]) if len(sys.argv) > 4 else 30,
        datetime.fromisoformat(sys.argv[5]) if len(sys.argv) > 5 else None,
    )
)
