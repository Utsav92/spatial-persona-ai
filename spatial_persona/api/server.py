"""FastAPI job backend. Local-only by default (binds 127.0.0.1); nothing is uploaded to third parties.

POST   /jobs                 multipart upload (file) + consent=true  -> {job_id}
GET    /jobs                 list
GET    /jobs/{id}            status.json (stage, progress, error, checkpoints)
DELETE /jobs/{id}            cancel running job (SIGTERM to pipeline process group)
GET    /jobs/{id}/assets     list produced files
GET    /jobs/{id}/assets/{name}  download
"""
from __future__ import annotations
import json, os, signal, subprocess, sys, time, uuid
from pathlib import Path
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Request
from fastapi.responses import FileResponse

ROOT = Path(os.environ.get("SP_JOBS_DIR", Path(__file__).resolve().parents[2] / "runs" / "jobs"))
ALLOWED = {".jpg", ".jpeg", ".png", ".mp4", ".mov", ".heic"}
app = FastAPI(title="Spatial Persona reconstruction backend", version="0.1.0")
_procs: dict[str, subprocess.Popen] = {}


def _status(jid: str) -> dict:
    p = ROOT / jid / "status.json"
    if not p.exists(): raise HTTPException(404, "unknown job")
    s = json.loads(p.read_text())
    proc = _procs.get(jid)
    if s.get("state") == "running" and proc is not None and proc.poll() is not None and proc.returncode != 0 and s.get("state") == "running":
        s.update(state="failed", error=s.get("error") or f"pipeline exited with code {proc.returncode}"); p.write_text(json.dumps(s, indent=1))
    return s


@app.post("/jobs")
async def create_job(file: UploadFile = File(...), consent: bool = Form(False), max_frames: int | None = Form(None),
                     gaussians: int = Form(15000), iters: int = Form(600)):
    if not consent:
        raise HTTPException(400, "Only consented human imagery or synthetic data may be processed: pass consent=true.")
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED: raise HTTPException(400, f"unsupported type {ext}; allowed {sorted(ALLOWED)}")
    jid = uuid.uuid4().hex[:12]; d = ROOT / jid; (d / "in").mkdir(parents=True)
    src = d / "in" / f"input{ext}"
    with open(src, "wb") as f:
        while chunk := await file.read(1 << 20): f.write(chunk)
    if ext == ".heic":  # HEIC -> JPG (macOS `sips`)
        jpg = src.with_suffix(".jpg"); subprocess.run(["sips", "-s", "format", "jpeg", str(src), "--out", str(jpg)], check=True, capture_output=True); src = jpg
    (d / "status.json").write_text(json.dumps(dict(job_id=jid, state="queued", stage="queued", progress=0.0, created=time.time(), error=None, checkpoints=[])))
    cmd = [sys.executable, "-m", "spatial_persona.pipeline", "--input", str(src), "--out", str(d / "out"), "--status", str(d / "status.json"),
           "--gaussians", str(gaussians), "--iters", str(iters)] + (["--max-frames", str(max_frames)] if max_frames else [])
    log = open(d / "pipeline.log", "w")
    _procs[jid] = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd=str(Path(__file__).resolve().parents[2]))
    return dict(job_id=jid)


@app.get("/jobs")
def list_jobs():
    return [json.loads(p.read_text()) for p in sorted(ROOT.glob("*/status.json"))] if ROOT.exists() else []


@app.get("/jobs/{jid}")
def job(jid: str): return _status(jid)


@app.delete("/jobs/{jid}")
def cancel(jid: str):
    s = _status(jid); proc = _procs.get(jid)
    if proc and proc.poll() is None:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        s.update(state="cancelled", error=None); (ROOT / jid / "status.json").write_text(json.dumps(s, indent=1))
    return s


@app.get("/jobs/{jid}/assets")
def assets(jid: str):
    b = ROOT / jid / "out" / "assets"       # the asset bundle (interchange spec); paths are relative to it
    return sorted(str(p.relative_to(b)) for p in b.rglob("*") if p.is_file()) if b.exists() else []


@app.get("/jobs/{jid}/assets/{name:path}")
def asset(jid: str, name: str):
    jdir = (ROOT / jid).resolve(); b = jdir / "out" / "assets"
    p = (b / name).resolve()
    if jdir not in p.parents or not p.is_file(): raise HTTPException(404)
    return FileResponse(p)


# ---------------- local conversation endpoints (ASR -> LLM -> TTS -> blendshape track); all local, nothing leaves the machine ----------------
import threading
_chat_lock = threading.Lock(); CHAT = ROOT.parent / "chat"


VOICES = {"af_heart", "af_bella", "af_nicole", "af_sky", "am_adam", "am_michael", "bf_emma", "bm_george"}


def _run_turn(text=None, wav=None, voice="af_heart", speed=1.0):
    from spatial_persona import conversation as cv
    CHAT.mkdir(parents=True, exist_ok=True); tid = uuid.uuid4().hex[:10]; d = CHAT / tid
    with _chat_lock: reply, w, tm = cv.turn(text=text, wav_in=wav, out_dir=str(d), voice=voice, speed=speed)
    t = json.loads((d / "turn.json").read_text())
    return {"id": tid, "heard": t["text_in"], "reply": reply, "fps": 30, "weights": t["weights"], "phonemes": t.get("phonemes", []), "engine": t.get("engine"), "audio_url": f"/chat/{tid}/audio", "timing": tm}


@app.post("/chat")
async def chat(req: Request):
    body = await req.json(); text = (body.get("text") or "").strip()
    if not text: raise HTTPException(400, "text required")
    voice = body.get("voice", "af_heart"); voice = voice if voice in VOICES else "af_heart"
    speed = max(0.7, min(1.3, float(body.get("speed", 1.0))))
    return await __import__("asyncio").to_thread(_run_turn, text, None, voice, speed)


@app.post("/chat/voice")
async def chat_voice(req: Request):
    """Body: raw WAV bytes recorded by the client (16-bit PCM)."""
    raw = await req.body()
    if len(raw) < 1000: raise HTTPException(400, "no audio")
    CHAT.mkdir(parents=True, exist_ok=True); p = CHAT / f"in_{uuid.uuid4().hex[:8]}.wav"; p.write_bytes(raw)
    return await __import__("asyncio").to_thread(_run_turn, None, str(p))


@app.post("/chat/reset")
def chat_reset():
    from spatial_persona import conversation as cv
    cv.HISTORY.clear(); return {"ok": True}


@app.get("/chat/{tid}/audio")
def chat_audio(tid: str):
    p = (CHAT / tid / "reply.wav").resolve()
    if CHAT.resolve() not in p.parents or not p.is_file(): raise HTTPException(404)
    return FileResponse(p, media_type="audio/wav")
