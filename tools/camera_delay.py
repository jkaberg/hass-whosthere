"""Record a camera's main stream with each frame's arrival time, to measure
the camera's own delay (light to RTSP frame).

Hold a millisecond clock (synced to network time) up to the camera while this
runs; afterwards read the clock in a few frames: arrival time minus the time
shown is the delay. Runs inside the Home Assistant container (Reolink
credentials and PyAV are there):

    docker exec -i <ha> python - <title> <seconds> <outdir> < tools/camera_delay.py
"""

import json
import os
import sys
import time

import av

title, seconds, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
entries = json.load(open("/config/.storage/core.config_entries"))["data"]["entries"]
d = next(e for e in entries if e["domain"] == "reolink" and e["title"] == title)["data"]
url = f"rtsp://{d['username']}:{d['password']}@{d['host']}:554/h264Preview_01_main"
os.makedirs(out, exist_ok=True)
c = av.open(url, options={"rtsp_transport": "tcp", "fflags": "nobuffer", "flags": "low_delay"}, timeout=10)
v = c.streams.video[0]
v.thread_type = "AUTO"
end = time.time() + seconds
n = 0
for pkt in c.demux(v):
    arrived = time.time()  # when the packet reached this host
    for f in pkt.decode():
        n += 1
        if n % 2 == 0:  # 10 per second is plenty
            f.to_image().resize((1280, 960)).save(os.path.join(out, f"{arrived:.3f}.jpg"), quality=85)
    if arrived > end:
        break
c.close()
print(f"{n} frames, saved {n // 2} to {out}")
