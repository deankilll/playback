"""One-off check: can a Modal container download YouTube audio with yt-dlp?

Run it yourself (it uses your Modal login and costs a few cents at most):

    pip install modal && modal setup
    modal run tools/yt_probe.py --url "https://www.youtube.com/watch?v=<any public video>"

It does NOT deploy anything and is not part of the live backend. It prints
OK / BLOCKED plus the error text and how long it took. Run it 2-3 times, since
YouTube blocks datacenter IPs on and off.
"""
import subprocess
import tempfile
import time

import modal

app = modal.App("playback-yt-probe")
image = modal.Image.debian_slim(python_version="3.11").apt_install("ffmpeg").pip_install("yt-dlp[default]")


@app.function(image=image, timeout=300)
def probe(url: str) -> dict:
    t0 = time.time()
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run(
            ["yt-dlp", "-f", "bestaudio", "-x", "--audio-format", "mp3", "--no-playlist",
             "--max-filesize", "80M", "-o", d + "/a.%(ext)s", url],
            capture_output=True, text=True)
        import os
        files = os.listdir(d)
        size = os.path.getsize(os.path.join(d, files[0])) if files else 0
    return {"ok": r.returncode == 0 and size > 0, "bytes": size, "seconds": round(time.time() - t0, 1),
            "error": (r.stderr or "")[-600:] if r.returncode else ""}


@app.local_entrypoint()
def main(url: str):
    res = probe.remote(url)
    print("OK" if res["ok"] else "BLOCKED", res)
