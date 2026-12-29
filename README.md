# OpenTracer — Golf Shot Tracer

Standalone, offline-capable golf shot tracer PWA. Pick a swing video or open the live camera on your phone — a pure-JavaScript tracker detects the ball flight automatically and draws an orange trace with a physics-based continuation arc. No account, pose model, cloud upload, or start-point tap required.

## How it works

- **Tracking (`static/js/shotTracker.js`):** Anchor-free, causal 3-frame symmetric-difference Track-Before-Detect (TBD) with hyperbolic perspective RANSAC and backward-ray vanished-ball origin snapping.
- **Estimated continuation (`projectTrajectory`):** Closed-form perspective projection of a quadratic-drag golf ball with decaying $v^2$ Magnus lift and sidespin curve, fitted with FPS-invariant Bayesian MAP priors and Huber IRLS.
- **On-device decoding (`static/js/mp4Demux.js`, `static/js/webcodecsTracer.js`):** Sequential frame-by-frame MP4/MOV decoding via `WebCodecs` (`VideoDecoder`), completely decoupled from `<video>` playback so frames around impact are not skipped. Unsupported codecs fall back to `POST /api/trace` when connected to the local server, or in-browser playback offline.
- **Self-contained `static/` folder:** `app.py` serves `static/` at `/`, so the `static/` directory can also be deployed straight to any static HTTPS host (Cloudflare Pages, Vercel, Netlify) with no build step.

## Run locally

Requires Python 3.12+ and `uv`:

```sh
uv sync
uv run uvicorn app:app --host 127.0.0.1 --port 8012
```

Open http://127.0.0.1:8012.

## Install on a Pixel / Android phone (offline PWA)

Chrome on Android requires a secure context (`HTTPS` or `http://localhost`) to install a PWA, access the live camera, and run `WebCodecs`.

### Option 1: USB-C once (runs standalone after unplugging)

1. Enable **USB debugging** on your phone (*Settings → About phone → tap Build number 7 times → System → Developer options → USB debugging*).
2. Plug the phone into your Mac and accept the USB debugging prompt.
3. With the server running on `127.0.0.1:8012`, forward the port:

   ```sh
   adb reverse tcp:8012 tcp:8012
   ```

4. In Chrome on your phone, open `http://localhost:8012` and tap **Install OpenTracer** (or `⋮` → **Add to home screen** → **Install**).
5. Unplug USB-C and launch **OpenTracer** from your home screen. To pull future updates, plug back in, run `adb reverse tcp:8012 tcp:8012`, reload once, and reopen the app.

### Option 2: Deploy `static/` to any HTTPS host (including GitHub Pages)

All paths under `static/` are relative, so it deploys cleanly at either a root domain (Cloudflare Pages, Vercel, Netlify) or a subpath (such as GitHub Pages at `https://<user>.github.io/opengolf/`). A GitHub Actions workflow (`.github/workflows/pages.yml`) is included: enable **Settings → Pages → Source: GitHub Actions** and push to `main`. (For iPhone/iPad, use Safari → Share → Add to Home Screen.)

## Tests & benchmarks

```sh
uv run python -m unittest discover -s tests -v
uv run python tests/benchmark_tracer.py
```
