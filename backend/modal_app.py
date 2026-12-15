"""Playback backend on Modal (no database).

Open to anyone (no password). Credits are protected by daily caps:
PER_IP_DAY splits per device/network and DAY_TOTAL splits for everyone.

v1.0.8: the split runs on CPU by default. Modal refuses GPU functions on an
account with no payment method ("Please add a payment method to use T4 GPU
functions"), so the GPU version never deployed. Set USE_GPU = True only after
a payment method is added to the Modal account.

GET  /health            -> {"ok": true, "version": "...", "gpu": false}

POST /split?stems=4|6   body: the audio file
  -> {"id": "<job id>"}; the split runs in the background (CPU, or T4 GPU).
  -> 429 {"error": "limit_ip" | "limit_day"} when a cap is reached
GET  /result/<id>
  -> 202 {"state": "running"} while working
  -> 200 application/octet-stream when done:
       4 bytes little-endian = length of a JSON header,
       JSON {"stems": [{"name": "vocals", "size": 123}, ...]},
       then the MP3 files back to back in that order.
  -> 422 {"error": "too_long" | "bad_audio" | "failed"}
Nothing is stored: the audio lives only in the job's memory, and a job's
result is kept by Modal for a limited time.
"""
import datetime
import json
import os
import struct
import subprocess
import tempfile

import modal

app = modal.App("playback")

MODELS = {4: "htdemucs", 6: "htdemucs_6s"}
VERSION = "1.0.8"
USE_GPU = False          # True needs a payment method on the Modal account
MAX_SECONDS = 10 * 60
MAX_BYTES = 80 * 1024 * 1024
PER_IP_DAY = 5
DAY_TOTAL = 15

_base = modal.Image.debian_slim(python_version="3.11").apt_install("ffmpeg")
if USE_GPU:
    _base = _base.pip_install("torch==2.5.1", "torchaudio==2.5.1")
else:
    # CPU-only torch: a much smaller image, so a cold start is faster.
    _base = _base.pip_install("torch==2.5.1", "torchaudio==2.5.1", index_url="https://download.pytorch.org/whl/cpu")
split_image = (
    _base.pip_install("demucs==4.0.1", "soundfile", "numpy<2")
    .run_commands("python -c \"from demucs.pretrained import get_model; get_model('htdemucs'); get_model('htdemucs_6s')\"")
)
SPLIT_RES = {"gpu": "T4"} if USE_GPU else {"cpu": 8.0, "memory": 8192}
web_image = modal.Image.debian_slim(python_version="3.11").pip_install("fastapi[standard]")
limits = modal.Dict.from_name("playback-limits", create_if_missing=True)


class SplitError(Exception):
    pass


@app.function(image=split_image, timeout=25 * 60, **SPLIT_RES)
def split(audio: bytes, stems: int) -> dict:
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "song")
        with open(src, "wb") as f:
            f.write(audio)
        wav = os.path.join(d, "song.wav")
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-ac", "2", "-ar", "44100", wav], capture_output=True)
        if r.returncode:
            raise SplitError("bad_audio")
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", wav],
                                   capture_output=True, text=True).stdout.strip() or 0)
        if dur > MAX_SECONDS:
            raise SplitError("too_long")
        out = os.path.join(d, "out")
        r = subprocess.run(["python", "-m", "demucs", "-n", MODELS[stems], "-d", "cuda" if USE_GPU else "cpu", "--mp3", "--mp3-bitrate", "192",
                            "-o", out, "--filename", "{stem}.{ext}", wav], capture_output=True, text=True)
        if r.returncode:
            print(r.stderr[-3000:])
            raise SplitError("failed")
        folder = os.path.join(out, MODELS[stems])
        return {name[:-4]: open(os.path.join(folder, name), "rb").read() for name in sorted(os.listdir(folder)) if name.endswith(".mp3")}


@app.function(image=web_image)
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def web():
    from fastapi import FastAPI, Request, Response
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse

    api = FastAPI()
    api.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    def client_ip(req: Request) -> str:
        fwd = req.headers.get("x-forwarded-for", "")
        return fwd.split(",")[0].strip() or (req.client.host if req.client else "?")

    async def take_slot(req: Request):
        day = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
        k_day, k_ip = "d:" + day, "i:" + day + ":" + client_ip(req)
        n_day = await limits.get.aio(k_day, 0)
        n_ip = await limits.get.aio(k_ip, 0)
        if n_day >= DAY_TOTAL:
            return "limit_day"
        if n_ip >= PER_IP_DAY:
            return "limit_ip"
        await limits.put.aio(k_day, n_day + 1)
        await limits.put.aio(k_ip, n_ip + 1)
        return None

    @api.get("/health")
    async def health():
        return {"ok": True, "version": VERSION, "gpu": USE_GPU, "max_seconds": MAX_SECONDS}

    @api.post("/split")
    async def start(req: Request, stems: int = 4):
        if stems not in MODELS:
            return JSONResponse({"error": "stems"}, 400)
        body = await req.body()
        if not body:
            return JSONResponse({"error": "empty"}, 400)
        if len(body) > MAX_BYTES:
            return JSONResponse({"error": "too_big"}, 413)
        over = await take_slot(req)
        if over:
            return JSONResponse({"error": over}, 429)
        call = await split.spawn.aio(body, stems)
        return {"id": call.object_id}

    @api.get("/result/{call_id}")
    async def result(req: Request, call_id: str):
        try:
            call = modal.FunctionCall.from_id(call_id)
            files = await call.get.aio(timeout=0)
        except modal.exception.FunctionTimeoutError:
            return JSONResponse({"error": "failed"}, 422)
        except (TimeoutError, modal.exception.TimeoutError):
            return JSONResponse({"state": "running"}, 202)
        except SplitError as e:
            return JSONResponse({"error": str(e)}, 422)
        except Exception as e:  # expired id, crash, etc.
            print("result error", repr(e))
            return JSONResponse({"error": "failed"}, 422)
        head = json.dumps({"stems": [{"name": k, "size": len(v)} for k, v in files.items()]}).encode()
        return Response(struct.pack("<I", len(head)) + head + b"".join(files.values()), media_type="application/octet-stream")

    return api
