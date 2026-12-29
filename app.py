from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from server_tracer import UnusableVideo, trace_video_file

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MAX_VIDEO_BYTES = 180 * 1024 * 1024  # 180 MB

app = FastAPI(title="OpenTracer · Golf Shot Tracer", version="0.1.0")


@app.get("/sw.js", include_in_schema=False)
def service_worker() -> FileResponse:
    return FileResponse(
        STATIC_DIR / "sw.js",
        media_type="text/javascript",
        headers={"Cache-Control": "no-cache", "Service-Worker-Allowed": "/"},
    )


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "version": "0.1.0"}


@app.post("/api/trace")
async def trace_swing_video(video: UploadFile = File(...)) -> dict:
    """Optional server fallback: decode every frame sequentially and run shotTracker.js."""
    video_bytes = await video.read(MAX_VIDEO_BYTES + 1)
    if not video_bytes:
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")
    if len(video_bytes) > MAX_VIDEO_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Video exceeds the {MAX_VIDEO_BYTES // (1024 * 1024)} MB limit.",
        )
    suffix = os.path.splitext(video.filename or "swing.mp4")[1] or ".mp4"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(video_bytes)
            tmp_path = tmp.name
        result = await asyncio.to_thread(trace_video_file, tmp_path)
        print(
            f"[trace] frames={result['frames_read']} fps={result['fps']} "
            f"pts={len(result['points'])} tail={len(result['tail'])} "
            f"ready={result['saw_ready']} mono={result['monotonic_pts']} "
            f"elapsed={result['elapsed_s']:.2f}s",
            flush=True,
        )
        return result
    except UnusableVideo as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


@app.get("/tracer", include_in_schema=False)
def tracer_alias() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


# Serve static/ at / so the same folder also deploys directly to any static HTTPS host.
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8012"))
    uvicorn.run("app:app", host="127.0.0.1", port=port, reload=True)
