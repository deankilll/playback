"""Playback backend on Modal (no database).

POST /split?stems=4|6   header X-Pass: <app password>, body: the audio file
  -> {"id": "<job id>"}; the split runs on a T4 GPU in the background.
GET  /result/<id>       header X-Pass
  -> 202 {"state": "running"} while working
  -> 200 application/octet-stream when done:
       4 bytes little-endian = length of a JSON header,
       JSON {"stems": [{"name": "vocals", "size": 123}, ...]},
       then the MP3 files back to back in that order.
  -> 422 {"error": "too_long" | "bad_audio" | "failed"}
Nothing is stored: the audio lives only in the job's memory, and a job's
result is kept by Modal for a limited time.
"""
import hmac
import json
import os
import struct
import subprocess
import tempfile

import modal

app = modal.App("playback")

MODELS = {4: "htdemucs", 6: "htdemucs_6s"}
MAX_SECONDS = 12 * 60
MAX_BYTES = 80 * 1024 * 1024

gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install("torch==2.5.1", "torchaudio==2.5.1", "demucs==4.0.1", "soundfile", "numpy<2")
    .run_commands("python -c \"from demucs.pretrained import get_model; get_model('htdemucs'); get_model('htdemucs_6s')\"")
)
web_image = modal.Image.debian_slim(python_version="3.11").pip_install("fastapi[standard]")
auth = modal.Secret.from_name("playback-auth")  # APP_PASSWORD


class SplitError(Exception):
    pass


@app.function(image=gpu_image, gpu="T4", timeout=20 * 60)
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
        r = subprocess.run(["python", "-m", "demucs", "-n", MODELS[stems], "--mp3", "--mp3-bitrate", "192",
                            "-o", out, "--filename", "{stem}.{ext}", wav], capture_output=True, text=True)
        if r.returncode:
            print(r.stderr[-3000:])
            raise SplitError("failed")
        folder = os.path.join(out, MODELS[stems])
        return {name[:-4]: open(os.path.join(folder, name), "rb").read() for name in sorted(os.listdir(folder)) if name.endswith(".mp3")}


@app.function(image=web_image, secrets=[auth])
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def web():
    from fastapi import FastAPI, Request, Response
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse

    api = FastAPI()
    api.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    def ok(req: Request) -> bool:
        given = req.headers.get("x-pass", "").encode()
        return hmac.compare_digest(given, os.environ["APP_PASSWORD"].encode())

    @api.get("/ping")
    async def ping(req: Request):
        return {"ok": ok(req)}

    @api.post("/split")
    async def start(req: Request, stems: int = 4):
        if not ok(req):
            return JSONResponse({"error": "auth"}, 401)
        if stems not in MODELS:
            return JSONResponse({"error": "stems"}, 400)
        body = await req.body()
        if not body:
            return JSONResponse({"error": "empty"}, 400)
        if len(body) > MAX_BYTES:
            return JSONResponse({"error": "too_big"}, 413)
        call = await split.spawn.aio(body, stems)
        return {"id": call.object_id}

    @api.get("/result/{call_id}")
    async def result(req: Request, call_id: str):
        if not ok(req):
            return JSONResponse({"error": "auth"}, 401)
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
