import base64
import datetime
import json
import mimetypes
import os
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
HOST = os.environ.get("TELA_HOST", "127.0.0.1")
PORT = int(os.environ.get("TELA_PORT", "8788"))


def _resolve_tela_exe() -> Path:
    env_exe = (os.environ.get("TELA_EXE") or "").strip()
    if env_exe:
        return Path(env_exe)
    found = shutil.which("tela")
    if found:
        return Path(found)
    local_bin = BASE_DIR / "bin" / ("tela.exe" if os.name == "nt" else "tela")
    return local_bin if local_bin.exists() else Path("tela")


def _resolve_comfyui_models() -> Path:
    env_dir = (os.environ.get("COMFYUI_MODELS") or "").strip()
    if env_dir:
        return Path(env_dir)
    candidates = [
        Path.home() / "ComfyUI" / "models",
        Path("C:/ComfyUI/ComfyUI/models"),
        BASE_DIR.parent / "ComfyUI" / "models",
    ]
    for c in candidates:
        if c.exists():
            return c
    return BASE_DIR / "comfy_models"


TELA_EXE = _resolve_tela_exe()
LLAMA_SERVER_EXE = (os.environ.get("LLAMA_SERVER_EXE") or "").strip() or shutil.which("llama-server") or "llama-server"
TELA_MODELS = Path(os.environ.get("TELA_MODELS", str(BASE_DIR / "models")))
COMFYUI_MODELS = _resolve_comfyui_models()
OUTPUT_DIR = Path(os.environ.get("TELA_OUTPUT_DIR", str(BASE_DIR / "outputs")))
SPILL_DIR = Path(os.environ.get("TELA_SPILL_DIR", str(BASE_DIR / "spill")))
UPLOAD_DIR = BASE_DIR / "uploads"
PANEL_DIR = BASE_DIR

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SPILL_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]|\x1b\][^\x07]*\x07|\x1b_G[^\x1b]*\x1b\\")
SGR_OR_BLOCK_RE = re.compile(r"\x1b\[([0-9;]+)m|([▀▄█])")
KITTY_APC_RE = re.compile(r"\x1b_G([^;]*);([^\x1b]*)\x1b\\")

STATE_LOCK = threading.Lock()
JOB_STATE = {
    "running": False,
    "status": "idle",
    "started_at": None,
    "finished_at": None,
    "elapsed": 0.0,
    "step": 0,
    "total_steps": 0,
    "phase": "",
    "vram": "",
    "speed": "",
    "last_step_ts": None,
    "last_logged_step": 0,
    "output_file": None,
    "preview_seq": 0,
    "command": "",
    "logs": [],
    "error": None,
    "current_job": "",
}
RENDER_QUEUE = []
QUEUE_COUNTER = 0
PREVIEW_PNG_BYTES = None
CURRENT_PROC = None
SERVE_PROC = None
SERVE_PORT = 8765
SERVE_SIGNATURE = None
SERVE_LOCK = threading.Lock()


def serve_http_json(method: str, path: str, body=None, timeout: float = 15.0):
    url = f"http://127.0.0.1:{SERVE_PORT}{path}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return json.loads(raw.decode("utf-8")) if raw else {}
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        raise RuntimeError(f"HTTP {exc.code}: {err_body or exc.reason}") from exc


def file_to_data_uri(fpath: str) -> str:
    p = Path(fpath)
    if not p.exists() or not p.is_file():
        return fpath
    ctype = mimetypes.guess_type(str(p))[0] or "application/octet-stream"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{ctype};base64,{b64}"


def image_to_resized_data_uri(fpath: str, max_edge: int = 448) -> str:
    p = Path(fpath)
    if not p.exists() or not p.is_file():
        return fpath
    try:
        from PIL import Image
        import io
        with Image.open(p) as im:
            im = im.convert("RGB")
            w, h = im.size
            if max(w, h) > max_edge:
                scale = max_edge / float(max(w, h))
                im = im.resize((max(64, int(w * scale)), max(64, int(h * scale))), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=85)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{b64}"
    except Exception:
        return file_to_data_uri(fpath)


def is_serve_alive() -> bool:
    try:
        r = serve_http_json("GET", "/health", timeout=1.5)
        return r.get("status") == "ok" or bool(r)
    except Exception:
        return False


def stop_warm_server():
    global SERVE_PROC, SERVE_SIGNATURE
    with SERVE_LOCK:
        if SERVE_PROC is not None:
            try:
                SERVE_PROC.terminate()
                SERVE_PROC.wait(timeout=5)
            except Exception:
                try:
                    SERVE_PROC.kill()
                except Exception:
                    pass
            SERVE_PROC = None
        SERVE_SIGNATURE = None


def ensure_warm_server(checkpoint: str, loras: list, vram_budget: str, ram_budget: str, spill_dir: str, quant_dit: str):
    global SERVE_PROC, SERVE_SIGNATURE
    sig = json.dumps({
        "checkpoint": checkpoint,
        "loras": loras,
        "vram_budget": vram_budget,
        "ram_budget": ram_budget,
        "spill_dir": spill_dir,
        "quant_dit": quant_dit,
    }, sort_keys=True)

    with SERVE_LOCK:
        if SERVE_PROC is not None and SERVE_PROC.poll() is None and SERVE_SIGNATURE == sig and is_serve_alive():
            return True
        if SERVE_PROC is not None:
            try:
                SERVE_PROC.terminate()
                SERVE_PROC.wait(timeout=5)
            except Exception:
                try:
                    SERVE_PROC.kill()
                except Exception:
                    pass
            SERVE_PROC = None
            SERVE_SIGNATURE = None

        cmd = [str(TELA_EXE), "serve", "--checkpoint", checkpoint, "--listen", f"127.0.0.1:{SERVE_PORT}"]
        valid_loras = [l for l in (loras or []) if (l.get("path") or "").strip()]
        if not valid_loras:
            cmd += ["--lora", "none"]
        else:
            for l in valid_loras:
                lpath = l["path"].strip()
                strength = str(l.get("strength", "1.0")).strip()
                mode = (l.get("mode") or "branch").strip()
                cmd += ["--lora", f"{lpath}:{strength}:{mode}" if mode else f"{lpath}:{strength}"]
        if quant_dit and quant_dit != "auto":
            cmd += ["--quant", f"dit={quant_dit}"]
        if vram_budget:
            cmd += ["--vram-budget", vram_budget]
        if ram_budget:
            cmd += ["--ram-budget", ram_budget]
        if spill_dir:
            cmd += ["--spill-dir", spill_dir]

        env = os.environ.copy()
        env["TELA_MODELS"] = str(TELA_MODELS)
        env["COMFYUI_MODELS"] = str(COMFYUI_MODELS)
        env["TELA_OUTPUT_DIR"] = str(OUTPUT_DIR)

        SERVE_PROC = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
            cwd=str(OUTPUT_DIR),
        )
        SERVE_SIGNATURE = sig

    # Wait up to 90s for tela serve /health to respond
    deadline = time.time() + 90.0
    while time.time() < deadline:
        if SERVE_PROC is None or SERVE_PROC.poll() is not None:
            return False
        if is_serve_alive():
            return True
        time.sleep(0.6)
    return False


def encode_rgb_to_png(width: int, height: int, rgb: bytes) -> bytes:
    if width <= 0 or height <= 0 or len(rgb) < width * height * 3:
        return b""
    stride = width * 3
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # PNG filter type 0 (None)
        start = y * stride
        raw.extend(rgb[start:start + stride])

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=3)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def update_preview_png(png_bytes: bytes):
    global PREVIEW_PNG_BYTES
    if not png_bytes:
        return
    with STATE_LOCK:
        PREVIEW_PNG_BYTES = png_bytes
        JOB_STATE["preview_seq"] += 1


def parse_halfblock_row(raw_line: str):
    """Parse one ANSI truecolor half-block row into (top_rgb_row, bot_rgb_row) lists of (r,g,b)."""
    if "▀" not in raw_line and "▄" not in raw_line:
        return None
    fg = (0, 0, 0)
    bg = (0, 0, 0)
    top = []
    bot = []
    for m in SGR_OR_BLOCK_RE.finditer(raw_line):
        sgr, ch = m.group(1), m.group(2)
        if sgr is not None:
            parts = [int(x) for x in sgr.split(";") if x.isdigit()]
            i = 0
            while i < len(parts):
                code = parts[i]
                if code == 0:
                    fg = (0, 0, 0)
                    bg = (0, 0, 0)
                    i += 1
                elif code == 38 and i + 4 < len(parts) and parts[i + 1] == 2:
                    fg = (parts[i + 2], parts[i + 3], parts[i + 4])
                    i += 5
                elif code == 48 and i + 4 < len(parts) and parts[i + 1] == 2:
                    bg = (parts[i + 2], parts[i + 3], parts[i + 4])
                    i += 5
                else:
                    i += 1
        elif ch:
            if ch == "▀":
                top.append(fg)
                bot.append(bg)
            elif ch == "▄":
                top.append(bg)
                bot.append(fg)
            elif ch == "█":
                top.append(fg)
                bot.append(fg)
    if len(top) < 8:
        return None
    return top, bot


def flush_halfblock_frame(rows_buf):
    if len(rows_buf) < 4:
        return
    w = min(len(r[0]) for r in rows_buf)
    if w < 8:
        return
    h = len(rows_buf) * 2
    rgb = bytearray(w * h * 3)
    idx = 0
    for top, bot in rows_buf:
        for r, g, b in top[:w]:
            rgb[idx] = r; rgb[idx + 1] = g; rgb[idx + 2] = b; idx += 3
        for r, g, b in bot[:w]:
            rgb[idx] = r; rgb[idx + 1] = g; rgb[idx + 2] = b; idx += 3
    png = encode_rgb_to_png(w, h, bytes(rgb))
    update_preview_png(png)


def inspect_checkpoint_header(p: Path, size_mb: float):
    """Read only the JSON header of a .safetensors file (~0.1 ms) to classify Tela H3 compatibility."""
    if size_mb < 7500.0:
        return "other", "Diğer / Küçük"
    low = p.name.lower()
    try:
        with open(p, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            if n > 50 * 1024 * 1024:
                return "other", "Bilinmiyor"
            hdr = json.loads(f.read(n).decode("utf-8", errors="replace"))
    except Exception:
        return "other", "Okunamadı"

    keys = [k for k in hdr.keys() if k != "__metadata__"]
    qkv_meta = None
    for k in keys:
        if k.endswith("blocks.0.attn.qkv_proj.weight") or k.endswith("blocks.0.attn.qkv.weight"):
            qkv_meta = hdr.get(k)
            break
    if not qkv_meta:
        # Check if it is even an H3 model (50 blocks + audio/video)
        if not any("blocks.49." in k for k in keys):
            return "other", "H3 Değil"

    blocks = set()
    has_aud = False
    for k in keys:
        if "blocks." in k:
            part = k.split("blocks.", 1)[1].split(".", 1)[0]
            if part.isdigit():
                blocks.add(int(part))
        if "audio" in k:
            has_aud = True

    n_blocks = len(blocks)
    shape = (qkv_meta or {}).get("shape") or []
    if len(shape) == 2 and shape[1] == 4032:
        return "unsupported", "w6a8 (Uyumsuz)"
    if "w6a8" in low:
        return "unsupported", "w6a8 (Uyumsuz)"
    if n_blocks != 50:
        return "unsupported", f"{n_blocks} blok (50 gerekli)"

    if "h3-image" in low or "h3_image" in low or not has_aud:
        return "image_ok", "H3 Görsel"

    if "nvfp4" in low:
        return "video_ok", "H3 Video · NVFP4"
    if "w4a8" in low or "int4" in low:
        return "video_ok", "H3 Video · 4-bit"
    if "int8" in low or (qkv_meta and qkv_meta.get("dtype") == "I8"):
        return "video_ok", "H3 Video · INT8"
    return "video_ok", "H3 Video"


UNCENSORED_RE = re.compile(r"uncensored|uncnr|heretic|abliterat|ablit|hauhaucs|defiant", re.IGNORECASE)
UNCENSORED_ONLY = os.environ.get("TELA_UNCENSORED_ONLY", "0").strip() == "1"


def get_llm_roots():
    roots = []
    extra = (os.environ.get("TELA_LLM_DIRS") or "").strip()
    if extra:
        for idx, raw in enumerate(extra.split(os.pathsep), 1):
            raw = raw.strip()
            if raw:
                roots.append((f"custom{idx}", Path(raw)))
    roots.extend([
        ("tela", TELA_MODELS / "llm"),
        ("comfy_llm", COMFYUI_MODELS / "LLM"),
        ("comfy_te", COMFYUI_MODELS / "text_encoders"),
        ("lmstudio", Path.home() / ".lmstudio" / "models"),
        ("home_comfy", Path.home() / "ComfyUI" / "models" / "LLM"),
    ])
    return roots


def scan_mmproj_ggufs():
    roots = get_llm_roots()
    seen = set()
    items = []
    for src, root in roots:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*mmproj*.gguf")):
            if UNCENSORED_ONLY and not UNCENSORED_RE.search(p.name):
                continue
            key = str(p).lower()
            if key in seen:
                continue
            seen.add(key)
            try:
                mb = p.stat().st_size / (1024 * 1024)
            except OSError:
                continue
            items.append({
                "name": p.name,
                "label": f"👁️ [{src}] {p.parent.name}/{p.name} ({mb:.0f} MB)",
                "path": str(p),
            })
    return items


def find_best_mmproj(model_path: Path) -> str:
    candidates = list(model_path.parent.glob("*mmproj*.gguf"))
    if not candidates:
        return ""
    if len(candidates) == 1:
        return str(candidates[0])
    m_tokens = set(re.findall(r"[a-z0-9]+", model_path.stem.lower()))
    best_p = None
    best_score = -1
    for c in candidates:
        c_tokens = set(re.findall(r"[a-z0-9]+", c.stem.lower())) - {"mmproj", "f16", "bf16", "q8", "0", "gguf"}
        score = len(m_tokens & c_tokens)
        # Prefer exact family match (e.g. 9b, 4b, 27b, deepseek, inkling, qwen3)
        for key in ("deepseek", "inkling", "27b", "9b", "4b", "3b", "35b", "heretic", "hauhaucs"):
            if key in model_path.stem.lower() and key in c.stem.lower():
                score += 5
        if score > best_score:
            best_score = score
            best_p = c
    return str(best_p) if (best_p and best_score >= 2) else ""


def scan_llm_ggufs():
    roots = get_llm_roots()
    skip_words = ("mmproj", "umt5", "t5-", "seedvr", "qwen3vl-32b-minimax", "clip", "vae")
    seen = set()
    items = []
    for src, root in roots:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*.gguf")):
            low = p.name.lower()
            if any(w in low for w in skip_words):
                continue
            if UNCENSORED_ONLY and not UNCENSORED_RE.search(p.name):
                continue
            try:
                size_gb = p.stat().st_size / (1024 ** 3)
            except OSError:
                continue
            if size_gb < 0.4:
                continue
            key = str(p).lower()
            if key in seen:
                continue
            seen.add(key)
            mmproj = find_best_mmproj(p)
            items.append({
                "name": p.name,
                "label": f"{'👁️ ' if mmproj else ''}[{src}] {p.name} ({size_gb:.2f} GB)",
                "path": str(p),
                "mmproj": mmproj,
                "has_vision": bool(mmproj),
                "size_gb": round(size_gb, 2),
            })
    return items


AUTO_PROMPT_LOCK = threading.Lock()
AUTO_PROMPT_STATE = {
    "running": False,
    "phase": "",
    "progress": 0,
    "elapsed": 0.0,
    "started_at": None,
    "error": None,
}
AUTO_PROMPT_PROC = None


def set_ap_state(**kwargs):
    with AUTO_PROMPT_LOCK:
        AUTO_PROMPT_STATE.update(kwargs)
        if AUTO_PROMPT_STATE["started_at"]:
            AUTO_PROMPT_STATE["elapsed"] = round(time.time() - AUTO_PROMPT_STATE["started_at"], 1)


def run_auto_h3_prompt(model_path: str, mmproj: str, idea: str, mode: str, duration: int, refs: list, custom_inst: str = ""):
    global AUTO_PROMPT_PROC
    mp = Path(model_path)
    if not mp.exists():
        raise RuntimeError(f"GGUF modeli bulunamadı: {model_path}")
    if not (Path(LLAMA_SERVER_EXE).exists() or shutil.which(str(LLAMA_SERVER_EXE))):
        raise RuntimeError(f"llama-server not found: {LLAMA_SERVER_EXE}")

    use_vision = bool(mmproj and Path(mmproj).exists() and refs)
    port = 8089
    cmd = [
        str(LLAMA_SERVER_EXE),
        "-m", str(mp),
        "-ngl", "99",
        "-c", "8192",
        "-np", "1",
        "-fa", "on",
        "--no-warmup",
        "--reasoning-budget", "0",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--jinja",
    ]
    if use_vision:
        cmd += ["--mmproj", str(mmproj)]

    t0 = time.time()
    set_ap_state(running=True, started_at=t0, elapsed=0.0, progress=10, error=None,
                 phase=f"🔄 LLM yükleniyor: {mp.name}" + (" (+ mmproj 👁️)" if use_vision else ""))
    err_log = Path(tempfile.gettempdir()) / "tela_llama_err.log"
    err_f = open(err_log, "wb")
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=err_f)
    AUTO_PROMPT_PROC = proc
    try:
        # Wait for health OK (up to 60s)
        deadline = time.time() + 60.0
        ready = False
        while time.time() < deadline:
            if proc.poll() is not None:
                try:
                    err_f.flush()
                    tail = err_log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-3:]
                    detail = " | ".join(tail)
                except Exception:
                    detail = ""
                raise RuntimeError(f"llama-server kapandı: {detail or 'VRAM veya mmproj uyumsuzluğu'}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.5) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            set_ap_state(progress=min(38, 12 + int((time.time() - t0) * 2)))
            time.sleep(0.5)
        if not ready:
            raise RuntimeError("llama-server zamanında açılamadı (60 sn doldu).")

        set_ap_state(progress=48, phase="👁️ Görseller + fikir işleniyor..." if use_vision else "✍️ H3 promptu yazılıyor...")

        extra_inst = f"\n\nUSER CUSTOM INSTRUCTIONS (HIGHEST PRIORITY - MUST FOLLOW):\n{custom_inst.strip()}" if custom_inst.strip() else ""

        if mode == "Ref2VA":
            sys_prompt = (
                "You are an expert MiniMax H3 Ref2VA video prompt director. "
                "Convert the user's short idea and reference images (<Picture 1>, <Picture 2>, <Picture 3>) into a complete "
                "6-section plain-text Ref2VA prompt using EXACTLY these 6 headers in order:\n"
                "subject_definitions:\n"
                "summary:\n"
                "retention_analysis:\n"
                "detailed_description:\n"
                "overall_soundscape:\n"
                "non_diegetic_music:\n\n"
                "Rules:\n"
                "- Output ONLY raw plain text. NO markdown bold (**), NO code fences, NO extra chatter.\n"
                "- Write vivid, concrete English descriptions (composition, lighting, camera motion, actions, sound). "
                "Keep spoken dialogue in its original language inside <d>[Language] ...</d> (e.g. <d>[Turkish] Merhaba!</d>).\n"
                "- In subject_definitions: define <Subject 1> from <Picture 1>, <Subject 2> from <Picture 2>, etc. using visual details seen in the images.\n"
                "- In summary: start with [reference generation].\n"
                "- In retention_analysis: mark each <Subject N> as fully_preserved (NEVER write (S1)/(S2) here).\n"
                "- In detailed_description: start with 1-2 sentences of visual style, then [Shot 1] (no timestamp), and [Shot 2] At 00:02.600, ... matching the target duration. Use <Subject N> (S1)/(S2) when speaking.\n"
                "- In overall_soundscape: concrete ambient and physical sounds.\n"
                "- In non_diegetic_music: background music mood or N/A."
                + extra_inst
            )
        else:
            sys_prompt = (
                "You are an expert MiniMax H3 video prompt director. "
                "Convert the user's short idea into a complete plain-text 3-section H3 prompt using EXACTLY these headers in order:\n"
                "integrated_multimodal_description:\n"
                "overall_soundscape:\n"
                "non_diegetic_music:\n\n"
                "Output ONLY raw plain text. NO markdown bold (**), NO code fences, NO extra chatter. "
                "Keep spoken dialogue inside <d>[Language] ...</d>."
                + extra_inst
            )

        user_text = f"Target duration: {duration} seconds.\nMode: {mode}.\nUser idea:\n{idea}"
        if use_vision:
            user_content = [{"type": "text", "text": user_text}]
            for idx, r in enumerate(refs[:3], start=1):
                rp = (r.get("path") or "").strip()
                if rp and Path(rp).exists():
                    user_content.append({"type": "text", "text": f"<Picture {idx}>:"})
                    user_content.append({"type": "image_url", "image_url": {"url": image_to_resized_data_uri(rp, 448)}})
        else:
            user_content = user_text

        req_body = {
            "model": mp.stem,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.65,
            "max_tokens": 900,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(req_body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        set_ap_state(progress=72, phase="✍️ H3 promptu üretiliyor...")
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                res_data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as he:
            body_err = ""
            try:
                body_err = he.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            raise RuntimeError(f"HTTP {he.code}: {body_err or he.reason}") from he

        content = (res_data.get("choices", [{}])[0].get("message", {}).get("content") or "").strip()
        # Strip <think>...</think> blocks or accidental code fences
        content = re.sub(r"<think>[\s\S]*?</think>", "", content, flags=re.IGNORECASE).strip()
        content = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", content).strip()
        if not content:
            raise RuntimeError("Model boş cevap döndürdü (düşünme token limiti dolmuş olabilir).")
        dt = round(time.time() - t0, 1)
        set_ap_state(running=False, progress=100, elapsed=dt, phase=f"✅ Tamamlandı ({dt} sn) · VRAM boşaltıldı")
        return content, dt
    except Exception as exc:
        set_ap_state(running=False, progress=0, error=str(exc), phase="❌ Hata: " + str(exc))
        raise
    finally:
        AUTO_PROMPT_PROC = None
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            err_f.close()
        except Exception:
            pass


def scan_safetensors(subfolder: str, min_mb: float = 1.0):
    roots = [("tela", TELA_MODELS / subfolder), ("comfyui", COMFYUI_MODELS / subfolder)]
    seen = set()
    items = []
    is_ckpt = (subfolder == "diffusion_models")
    for source, root in roots:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*.safetensors")):
            try:
                st = p.stat()
                size_mb = st.st_size / (1024 * 1024)
                mtime = st.st_mtime
            except OSError:
                continue
            if size_mb < min_mb:
                continue
            rel = p.relative_to(root).as_posix()
            key = (source, rel.lower())
            if key in seen:
                continue
            seen.add(key)
            entry = {
                "name": p.name,
                "label": f"[{source}] {rel} ({size_mb/1024:.2f} GB)" if size_mb >= 1024 else f"[{source}] {rel} ({size_mb:.0f} MB)",
                "rel": rel,
                "path": str(p),
                "source": source,
                "size_gb": round(size_mb / 1024, 2),
                "mtime": mtime,
            }
            if is_ckpt:
                compat, reason = inspect_checkpoint_header(p, size_mb)
                entry["compat"] = compat
                entry["compat_note"] = reason
            items.append(entry)
    return items


def list_outputs():
    items = []
    if not OUTPUT_DIR.exists():
        return items
    exts = {".mp4", ".png", ".jpg", ".jpeg", ".webp", ".webm", ".mkv"}
    files = [p for p in OUTPUT_DIR.iterdir() if p.is_file() and p.suffix.lower() in exts]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for p in files[:80]:
        st = p.stat()
        items.append({
            "name": p.name,
            "url": f"/outputs/{urllib.parse.quote(p.name)}",
            "is_video": p.suffix.lower() in {".mp4", ".webm", ".mkv"},
            "size_mb": round(st.st_size / (1024 * 1024), 2),
            "mtime": datetime.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
            "has_meta": p.with_suffix(".json").exists(),
        })
    return items


def clean_line(raw: str) -> str:
    txt = ANSI_RE.sub("", raw)
    txt = txt.replace("\r", "").strip()
    return txt


def parse_progress(line: str):
    with STATE_LOCK:
        m_step = re.search(r"step\s+(\d+)\s*/\s*(\d+)", line, re.IGNORECASE)
        if m_step:
            cur_step = int(m_step.group(1))
            tot_step = int(m_step.group(2))
            now = time.time()
            if cur_step != JOB_STATE["step"]:
                if JOB_STATE["last_step_ts"] is not None and cur_step > JOB_STATE["step"]:
                    dt = now - JOB_STATE["last_step_ts"]
                    if dt > 0.05:
                        if not JOB_STATE["speed"] or "TOPS" not in JOB_STATE["speed"]:
                            JOB_STATE["speed"] = f"{dt:.2f} sn/step"
                        if cur_step > JOB_STATE["last_logged_step"]:
                            JOB_STATE["last_logged_step"] = cur_step
                            JOB_STATE["logs"].append(f"⚡ Adım {cur_step}/{tot_step} · {dt:.2f} sn/step")
                JOB_STATE["last_step_ts"] = now
            JOB_STATE["step"] = cur_step
            JOB_STATE["total_steps"] = tot_step
            JOB_STATE["phase"] = f"Adım {cur_step}/{tot_step}"
        elif "enc " in line.lower() and "dit " in line.lower():
            JOB_STATE["phase"] = line
        elif "encoding" in line.lower():
            JOB_STATE["phase"] = "Prompt & Referans kodlanıyor..."
        elif "decoding" in line.lower() or "vae" in line.lower():
            JOB_STATE["phase"] = "Video/Ses decode ediliyor..."
        elif "loading" in line.lower():
            JOB_STATE["phase"] = "Model yükleniyor..."

        m_sstep = re.search(r"([0-9.]+)\s*s/step", line, re.IGNORECASE)
        m_tops = re.search(r"([0-9.]+)\s*TOPS", line, re.IGNORECASE)
        if m_sstep:
            spd = f"{m_sstep.group(1)} sn/step"
            if m_tops:
                spd += f" · {m_tops.group(1)} TOPS"
            JOB_STATE["speed"] = spd

        m_vram = re.search(r"vram\s+([0-9.]+\s*/\s*[0-9.]+\s*GB[^|\n]*)", line, re.IGNORECASE)
        if m_vram:
            JOB_STATE["vram"] = m_vram.group(1).strip()


def run_render_thread(cmd, out_path: Path, prompt_tmp: Path):
    global CURRENT_PROC
    env = os.environ.copy()
    env["TELA_MODELS"] = str(TELA_MODELS)
    env["COMFYUI_MODELS"] = str(COMFYUI_MODELS)
    env["TELA_OUTPUT_DIR"] = str(OUTPUT_DIR)
    env["TELA_PREVIEW_PROTO"] = "kitty"
    env["TERM"] = "xterm-kitty"
    env["PYTHONUTF8"] = "1"

    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=str(OUTPUT_DIR),
            bufsize=0,
        )
        CURRENT_PROC = proc

        buf = b""
        hb_rows = []
        kitty_w = 0
        kitty_h = 0
        kitty_b64 = []
        last_hb_flush = time.time()

        while True:
            chunk = proc.stdout.read(4096)
            if not chunk:
                break
            buf += chunk

            # Extract any complete Kitty APC graphics sequences first
            if b"\x1b_G" in buf:
                try:
                    text_probe = buf.decode("utf-8", errors="ignore")
                except Exception:
                    text_probe = ""
                if "\x1b\\" in text_probe:
                    def handle_kitty(match):
                        nonlocal kitty_w, kitty_h, kitty_b64
                        hdr, data = match.group(1), match.group(2)
                        kv = {}
                        for item in hdr.split(","):
                            if "=" in item:
                                k, v = item.split("=", 1)
                                kv[k.strip()] = v.strip()
                        if "s" in kv and "v" in kv:
                            kitty_w = int(kv["s"])
                            kitty_h = int(kv["v"])
                            kitty_b64 = [data]
                        elif kitty_b64:
                            kitty_b64.append(data)
                        if kv.get("m", "0") == "0" and kitty_w > 0 and kitty_h > 0 and kitty_b64:
                            try:
                                raw_rgb = base64.b64decode("".join(kitty_b64))
                                png = encode_rgb_to_png(kitty_w, kitty_h, raw_rgb)
                                update_preview_png(png)
                            except Exception:
                                pass
                            kitty_b64 = []
                        return ""
                    cleaned_str = KITTY_APC_RE.sub(handle_kitty, text_probe)
                    # Only replace buf if no incomplete Kitty APC remains at tail
                    if "\x1b_G" not in cleaned_str:
                        buf = cleaned_str.encode("utf-8", errors="ignore")

            while b"\n" in buf:
                cut = buf.find(b"\n")
                raw_line = buf[:cut].decode("utf-8", errors="replace")
                buf = buf[cut + 1:]

                # Detect HUD redraw cursor-up sequence -> flush previous half-block frame
                if "\x1b[" in raw_line and ("A\r" in raw_line or "?25l" in raw_line):
                    if hb_rows:
                        flush_halfblock_frame(hb_rows)
                        hb_rows = []
                        last_hb_flush = time.time()

                parsed_hb = parse_halfblock_row(raw_line)
                if parsed_hb is not None:
                    hb_rows.append(parsed_hb)
                    # Also extract right-side HUD text (after the half-block pixels)
                    clean_right = clean_line(re.sub(r"[▀▄█]+", " ", raw_line))
                    if clean_right:
                        parse_progress(clean_right)
                    continue

                if hb_rows:
                    flush_halfblock_frame(hb_rows)
                    hb_rows = []
                    last_hb_flush = time.time()

                line = clean_line(raw_line)
                if not line:
                    continue
                if len(line) > 30 and sum(c in "░▒▓█▄▀■□· " for c in line) > len(line) * 0.55:
                    continue
                parse_progress(line)
                with STATE_LOCK:
                    JOB_STATE["logs"].append(line)
                    if len(JOB_STATE["logs"]) > 250:
                        JOB_STATE["logs"] = JOB_STATE["logs"][-250:]
                    if JOB_STATE["started_at"]:
                        JOB_STATE["elapsed"] = round(time.time() - JOB_STATE["started_at"], 1)

            if hb_rows and (time.time() - last_hb_flush) > 0.45:
                flush_halfblock_frame(hb_rows)
                hb_rows = []
                last_hb_flush = time.time()

        if hb_rows:
            flush_halfblock_frame(hb_rows)

        rc = proc.wait()
        with STATE_LOCK:
            JOB_STATE["running"] = False
            JOB_STATE["finished_at"] = time.time()
            if JOB_STATE["started_at"]:
                JOB_STATE["elapsed"] = round(JOB_STATE["finished_at"] - JOB_STATE["started_at"], 1)
            if JOB_STATE["status"] == "cancelled":
                JOB_STATE["phase"] = "Durduruldu"
            elif rc == 0 and out_path.exists():
                JOB_STATE["status"] = "done"
                JOB_STATE["phase"] = "Tamamlandı!"
                JOB_STATE["output_file"] = f"/outputs/{urllib.parse.quote(out_path.name)}"
            else:
                JOB_STATE["status"] = "error"
                JOB_STATE["phase"] = f"Hata (kod {rc})"
                JOB_STATE["error"] = JOB_STATE["logs"][-1] if JOB_STATE["logs"] else f"Çıkış kodu: {rc}"
    except Exception as exc:
        with STATE_LOCK:
            JOB_STATE["running"] = False
            JOB_STATE["status"] = "error"
            JOB_STATE["phase"] = "İstisna hatası"
            JOB_STATE["error"] = str(exc)
            JOB_STATE["logs"].append(f"ERROR: {exc}")
    finally:
        CURRENT_PROC = None
        try:
            if prompt_tmp.exists():
                prompt_tmp.unlink()
        except OSError:
            pass
        start_next_queued_job()


def run_warm_render_thread(job):
    out_path = job["out_path"]
    prompt_tmp = job["prompt_tmp"]
    meta = job["meta"]
    try:
        with STATE_LOCK:
            JOB_STATE["phase"] = "🔥 Sıcak motor hazırlanıyor (tela serve)..."
            JOB_STATE["logs"].append("🔥 Sıcak motor kontrol ediliyor...")

        ok = ensure_warm_server(
            meta["checkpoint"], meta["loras"],
            meta["vram_budget"], meta["ram_budget"], str(SPILL_DIR), meta["quant_dit"]
        )
        if not ok:
            raise RuntimeError("tela serve başlatılamadı! Standart moda dönüp tekrar dene.")

        body = {
            "prompt": meta["prompt"],
            "size": meta["size"],
            "frames": int(meta["frames"]),
            "audio": meta["audio"],
            "sampler": meta["sampler"],
        }
        if meta["seed"] and str(meta["seed"]).strip() != "":
            s_val = int(meta["seed"])
            if s_val >= 0:
                body["seed"] = s_val
        if meta["knots"]:
            body["knots"] = meta["knots"]
        elif meta["steps"]:
            body["steps"] = int(meta["steps"])
        if meta["cfg"]:
            body["cfg"] = float(meta["cfg"])
        if meta["shift"]:
            body["shift"] = meta["shift"]
        refs_list = []
        for r in (meta["refs"] or []):
            rp = (r.get("path") or "").strip()
            if rp:
                refs_list.append(file_to_data_uri(rp))
        if refs_list:
            body["refs"] = refs_list
        if meta["first_frame"]:
            body["first_frame"] = file_to_data_uri(meta["first_frame"])
        if meta["last_frame"]:
            body["last_frame"] = file_to_data_uri(meta["last_frame"])

        with STATE_LOCK:
            JOB_STATE["phase"] = "🔥 Sıcak motor ağırlıkları yüklüyor..."
            JOB_STATE["logs"].append("🔥 POST /v1/videos gönderiliyor...")

        created = None
        wait_deadline = time.time() + 180.0
        while time.time() < wait_deadline:
            with STATE_LOCK:
                if JOB_STATE["status"] == "cancelled":
                    JOB_STATE["running"] = False
                    JOB_STATE["phase"] = "Durduruldu"
                    return
                if JOB_STATE["started_at"]:
                    JOB_STATE["elapsed"] = round(time.time() - JOB_STATE["started_at"], 1)
            try:
                created = serve_http_json("POST", "/v1/videos", body=body, timeout=30.0)
                break
            except RuntimeError as exc:
                if "HTTP 503" in str(exc) or "still loading" in str(exc).lower():
                    with STATE_LOCK:
                        JOB_STATE["phase"] = "🔥 Sıcak motor ağırlıkları yüklüyor (ilk sefer)..."
                    time.sleep(1.5)
                    continue
                raise

        if not created:
            raise RuntimeError("Sıcak motor ağırlıkları yükleme süresi doldu.")

        vid_id = created.get("id")
        if not vid_id:
            raise RuntimeError(f"Sunucu video ID döndürmedi: {created}")

        tot_steps_est = int(meta["steps"]) if (meta.get("steps") and str(meta["steps"]).isdigit()) else (
            max(1, len([k for k in str(meta.get("knots", "")).split(",") if k.strip()]) - 1) if meta.get("knots") else 6
        )
        denoise_t0 = None

        while True:
            with STATE_LOCK:
                if JOB_STATE["status"] == "cancelled":
                    try:
                        serve_http_json("DELETE", f"/v1/videos/{vid_id}", timeout=5.0)
                    except Exception:
                        pass
                    JOB_STATE["running"] = False
                    JOB_STATE["phase"] = "Durduruldu"
                    return

            st = serve_http_json("GET", f"/v1/videos/{vid_id}", timeout=10.0)
            status = st.get("status", "")
            prog = int(st.get("progress") or 0)
            elap = float(st.get("elapsed_s") or 0.0)

            if prog > 0 and denoise_t0 is None:
                denoise_t0 = time.time()

            with STATE_LOCK:
                JOB_STATE["elapsed"] = round(time.time() - JOB_STATE["started_at"], 1) if JOB_STATE["started_at"] else elap
                JOB_STATE["step"] = prog
                JOB_STATE["total_steps"] = 100
                JOB_STATE["phase"] = f"🔥 Sıcak Motor · %{prog} ({status})"
                if prog > 0 and tot_steps_est > 0:
                    est_done_steps = (prog / 100.0) * tot_steps_est
                    ref_t = elap if elap > 0.2 else (time.time() - denoise_t0 if denoise_t0 else 0.0)
                    if est_done_steps >= 0.2 and ref_t > 0.2:
                        s_per_step = ref_t / est_done_steps
                        JOB_STATE["speed"] = f"~{s_per_step:.1f} sn/step"

            if status in ("completed", "done", "succeeded"):
                dl_url = f"http://127.0.0.1:{SERVE_PORT}/v1/videos/{vid_id}/content"
                with urllib.request.urlopen(dl_url, timeout=60.0) as resp, open(out_path, "wb") as f:
                    shutil.copyfileobj(resp, f)
                try:
                    serve_http_json("DELETE", f"/v1/videos/{vid_id}", timeout=5.0)
                except Exception:
                    pass
                with STATE_LOCK:
                    JOB_STATE["running"] = False
                    JOB_STATE["status"] = "done"
                    JOB_STATE["finished_at"] = time.time()
                    JOB_STATE["elapsed"] = round(JOB_STATE["finished_at"] - JOB_STATE["started_at"], 1)
                    JOB_STATE["phase"] = "🔥 Tamamlandı!"
                    JOB_STATE["output_file"] = f"/outputs/{urllib.parse.quote(out_path.name)}"
                    JOB_STATE["logs"].append(f"🔥 Sıcak motor tamamlandı ({JOB_STATE['elapsed']} sn): {out_path.name}")
                return
            elif status in ("failed", "error", "cancelled"):
                raise RuntimeError(st.get("error") or f"Sıcak motor hatası: {status}")

            time.sleep(0.7)
    except Exception as exc:
        with STATE_LOCK:
            JOB_STATE["running"] = False
            JOB_STATE["status"] = "error"
            JOB_STATE["phase"] = "Sıcak motor hatası"
            JOB_STATE["error"] = str(exc)
            JOB_STATE["logs"].append(f"ERROR (warm): {exc}")
    finally:
        try:
            if prompt_tmp.exists():
                prompt_tmp.unlink()
        except OSError:
            pass
        start_next_queued_job()


def launch_job_locked(job):
    global PREVIEW_PNG_BYTES
    PREVIEW_PNG_BYTES = None
    # Save companion metadata JSON right away
    try:
        meta_path = job["out_path"].with_suffix(".json")
        meta_path.write_text(json.dumps(job["meta"], ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass

    JOB_STATE.update({
        "running": True,
        "status": "running",
        "started_at": time.time(),
        "finished_at": None,
        "elapsed": 0.0,
        "step": 0,
        "total_steps": 0,
        "phase": "Başlatılıyor...",
        "vram": "",
        "speed": "",
        "last_step_ts": None,
        "last_logged_step": 0,
        "output_file": None,
        "preview_seq": 0,
        "command": " ".join(f'"{c}"' if " " in c else c for c in job["cmd"]),
        "logs": ["Başlatılıyor: " + job["output_name"]],
        "error": None,
        "current_job": job["output_name"],
    })
    if job.get("warm_mode") and int(job["meta"].get("frames", 124)) > 1:
        t = threading.Thread(target=run_warm_render_thread, args=(job,), daemon=True)
    else:
        t = threading.Thread(
            target=run_render_thread,
            args=(job["cmd"], job["out_path"], job["prompt_tmp"]),
            daemon=True,
        )
    t.start()


def start_next_queued_job():
    with STATE_LOCK:
        if JOB_STATE["running"] or not RENDER_QUEUE:
            return
        next_job = RENDER_QUEUE.pop(0)
        launch_job_locked(next_job)


class PanelHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def _send_json(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path, content_type=None):
        if not path.exists() or not path.is_file():
            self.send_error(404, "Not Found")
            return
        ctype = content_type or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        size = path.stat().st_size

        range_hdr = self.headers.get("Range")
        if range_hdr and range_hdr.startswith("bytes="):
            parts = range_hdr.replace("bytes=", "").split("-")
            start = int(parts[0]) if parts[0] else 0
            end = int(parts[1]) if len(parts) > 1 and parts[1] else size - 1
            end = min(end, size - 1)
            length = end - start + 1
            self.send_response(206)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(length))
            self.end_headers()
            with open(path, "rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(65536, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
            return

        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(size))
        self.end_headers()
        with open(path, "rb") as f:
            shutil.copyfileobj(f, self.wfile)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            return self._send_file(PANEL_DIR / "index.html", "text/html; charset=utf-8")

        if path == "/api/models":
            checkpoints = scan_safetensors("diffusion_models", min_mb=500.0)
            loras = scan_safetensors("loras", min_mb=1.0)
            return self._send_json({
                "checkpoints": checkpoints,
                "loras": loras,
                "llm_models": scan_llm_ggufs(),
                "mmproj_models": scan_mmproj_ggufs(),
                "output_dir": str(OUTPUT_DIR),
                "spill_dir": str(SPILL_DIR),
            })

        if path == "/api/status":
            with STATE_LOCK:
                snap = dict(JOB_STATE)
                if snap["running"] and snap["started_at"]:
                    snap["elapsed"] = round(time.time() - snap["started_at"], 1)
                snap["logs"] = list(JOB_STATE["logs"])
                snap["queue"] = [
                    {
                        "id": j["id"],
                        "output": j["output_name"],
                        "prompt_preview": j["prompt_preview"],
                        "size": j["size"],
                        "frames": j["frames"],
                    }
                    for j in RENDER_QUEUE
                ]
                snap["queue_len"] = len(RENDER_QUEUE)
                snap["warm_alive"] = SERVE_PROC is not None and SERVE_PROC.poll() is None
            return self._send_json(snap)

        if path == "/api/auto-prompt-status":
            with AUTO_PROMPT_LOCK:
                snap = dict(AUTO_PROMPT_STATE)
                if snap["running"] and snap["started_at"]:
                    snap["elapsed"] = round(time.time() - snap["started_at"], 1)
            return self._send_json(snap)

        if path == "/api/outputs":
            return self._send_json({"outputs": list_outputs()})

        if path == "/api/output-meta":
            qs = urllib.parse.parse_qs(parsed.query)
            fname = os.path.basename((qs.get("name") or [""])[0])
            if not fname:
                return self._send_json({"error": "Dosya adı eksik"}, 400)
            mpath = (OUTPUT_DIR / fname).with_suffix(".json")
            if not mpath.exists():
                return self._send_json({"error": "Bu video için kayıtlı ayar bulunamadı (önceki sürümden kalmış olabilir)."}, 404)
            try:
                return self._send_json(json.loads(mpath.read_text(encoding="utf-8")))
            except Exception as exc:
                return self._send_json({"error": str(exc)}, 500)

        if path == "/api/preview.png":
            with STATE_LOCK:
                data = PREVIEW_PNG_BYTES
            if not data:
                self.send_error(404, "No preview yet")
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return

        if path.startswith("/outputs/"):
            fname = urllib.parse.unquote(path[len("/outputs/"):])
            target = (OUTPUT_DIR / fname).resolve()
            if not str(target).startswith(str(OUTPUT_DIR.resolve())):
                self.send_error(403, "Forbidden")
                return
            return self._send_file(target)

        if path.startswith("/uploads/"):
            fname = urllib.parse.unquote(path[len("/uploads/"):])
            target = (UPLOAD_DIR / fname).resolve()
            if not str(target).startswith(str(UPLOAD_DIR.resolve())):
                self.send_error(403, "Forbidden")
                return
            return self._send_file(target)

        self.send_error(404, "Not Found")

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"

        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception:
            return self._send_json({"error": "Geçersiz JSON"}, 400)

        if path == "/api/upload":
            filename = os.path.basename(payload.get("filename", "ref.png"))
            data_b64 = payload.get("data", "")
            if "," in data_b64:
                data_b64 = data_b64.split(",", 1)[1]
            safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", filename)
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:18]
            out_name = f"{stamp}_{safe_name}"
            dest = UPLOAD_DIR / out_name
            try:
                dest.write_bytes(base64.b64decode(data_b64))
            except Exception as exc:
                return self._send_json({"error": str(exc)}, 400)
            return self._send_json({
                "path": str(dest),
                "name": filename,
                "url": f"/uploads/{urllib.parse.quote(out_name)}",
            })

        if path == "/api/open-outputs":
            try:
                os.startfile(str(OUTPUT_DIR))
                return self._send_json({"ok": True})
            except Exception as exc:
                return self._send_json({"error": str(exc)}, 500)

        if path == "/api/outputs/clear":
            archive_dir = OUTPUT_DIR / "_arsiv"
            archive_dir.mkdir(parents=True, exist_ok=True)
            exts = {".mp4", ".png", ".jpg", ".jpeg", ".webp", ".webm", ".mkv", ".json"}
            moved = 0
            for p in list(OUTPUT_DIR.iterdir()):
                if p.is_file() and p.suffix.lower() in exts:
                    try:
                        dest = archive_dir / p.name
                        if dest.exists():
                            dest = archive_dir / f"{p.stem}_{int(time.time())}{p.suffix}"
                        shutil.move(str(p), str(dest))
                        moved += 1
                    except Exception:
                        pass
            return self._send_json({"ok": True, "moved": moved})

        if path == "/api/cancel":
            global CURRENT_PROC
            with STATE_LOCK:
                if CURRENT_PROC is not None:
                    JOB_STATE["status"] = "cancelled"
                    try:
                        CURRENT_PROC.terminate()
                    except Exception:
                        pass
                    return self._send_json({"ok": True})
            return self._send_json({"ok": False, "error": "Aktif işlem yok"})

        if path == "/api/auto-prompt-cancel":
            if AUTO_PROMPT_PROC is not None:
                try:
                    AUTO_PROMPT_PROC.terminate()
                except Exception:
                    pass
            set_ap_state(running=False, progress=0, phase="⏹ İptal edildi · VRAM boşaltıldı")
            return self._send_json({"ok": True})

        if path == "/api/auto-prompt":
            with STATE_LOCK:
                if JOB_STATE["running"]:
                    return self._send_json({"error": "Video üretimi devam ederken Oto Prompt çalıştırılamaz (VRAM çakışmaması için bitmesini bekle)."}, 409)
            idea = (payload.get("idea") or "").strip()
            model_path = (payload.get("model_path") or "").strip()
            mmproj = (payload.get("mmproj") or "").strip()
            mode = (payload.get("mode") or "Ref2VA").strip()
            duration = int(payload.get("duration") or 5)
            refs = payload.get("refs") or []
            custom_inst = (payload.get("custom_inst") or "").strip()
            if not idea:
                return self._send_json({"error": "Önce Prompt kutusuna kısa bir fikir yaz (örn: 1 shot, 5 sn, ...)."}, 400)
            if not model_path:
                return self._send_json({"error": "Bir GGUF LLM modeli seç."}, 400)
            try:
                prompt_out, elapsed = run_auto_h3_prompt(model_path, mmproj, idea, mode, duration, refs, custom_inst)
                return self._send_json({"ok": True, "prompt": prompt_out, "elapsed": elapsed})
            except Exception as exc:
                return self._send_json({"error": str(exc)}, 500)

        if path == "/api/warm/free":
            try:
                if is_serve_alive():
                    serve_http_json("POST", "/free", timeout=10.0)
                    return self._send_json({"ok": True, "msg": "VRAM boşaltıldı (sıcak motor park edildi)."})
                return self._send_json({"ok": False, "error": "Sıcak motor şu an çalışmıyor."})
            except Exception as exc:
                return self._send_json({"ok": False, "error": str(exc)}, 500)

        if path == "/api/warm/stop":
            stop_warm_server()
            return self._send_json({"ok": True})

        if path == "/api/extract-last-frame":
            fname = os.path.basename(payload.get("name") or "")
            src = (OUTPUT_DIR / fname).resolve()
            if not fname or not src.exists():
                return self._send_json({"error": "Video bulunamadı."}, 404)
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:18]
            out_name = f"lastframe_{stamp}_{src.stem}.png"
            dest = UPLOAD_DIR / out_name
            try:
                r = subprocess.run(
                    ["ffmpeg", "-y", "-sseof", "-0.12", "-i", str(src), "-vframes", "1", str(dest)],
                    capture_output=True, text=True, timeout=20
                )
                if r.returncode != 0 or not dest.exists():
                    return self._send_json({"error": "Son kare çıkarılamadı: " + (r.stderr[-200:] if r.stderr else "")}, 500)
                return self._send_json({
                    "ok": True,
                    "path": str(dest),
                    "name": out_name,
                    "url": f"/uploads/{urllib.parse.quote(out_name)}",
                })
            except Exception as exc:
                return self._send_json({"error": str(exc)}, 500)

        if path == "/api/concat":
            names = payload.get("names") or []
            paths = []
            for n in names:
                p = (OUTPUT_DIR / os.path.basename(n)).resolve()
                if p.exists() and p.is_file():
                    paths.append(p)
            if len(paths) < 2:
                return self._send_json({"error": "Birleştirmek için en az 2 video seçmelisin."}, 400)
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            out_name = f"merged_{stamp}.mp4"
            out_path = OUTPUT_DIR / out_name
            list_file = Path(tempfile.gettempdir()) / f"tela_concat_{stamp}.txt"
            try:
                lines = [f"file '{str(p).replace(chr(39), chr(39)+chr(92)+chr(39)+chr(39))}'" for p in paths]
                list_file.write_text("\n".join(lines), encoding="utf-8")
                r = subprocess.run(
                    ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(list_file), "-c", "copy", str(out_path)],
                    capture_output=True, text=True, timeout=120
                )
                if r.returncode != 0 or not out_path.exists():
                    # Fallback re-encode if codecs/resolutions differ
                    r2 = subprocess.run(
                        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(list_file),
                         "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac", str(out_path)],
                        capture_output=True, text=True, timeout=180
                    )
                    if r2.returncode != 0 or not out_path.exists():
                        return self._send_json({"error": "Birleştirme hatası: " + (r2.stderr[-250:] if r2.stderr else "")}, 500)
                return self._send_json({
                    "ok": True,
                    "name": out_name,
                    "url": f"/outputs/{urllib.parse.quote(out_name)}",
                })
            except Exception as exc:
                return self._send_json({"error": str(exc)}, 500)
            finally:
                try:
                    if list_file.exists():
                        list_file.unlink()
                except OSError:
                    pass

        if path == "/api/queue/remove":
            jid = payload.get("id")
            with STATE_LOCK:
                before = len(RENDER_QUEUE)
                kept = []
                for j in RENDER_QUEUE:
                    if j["id"] == jid:
                        try:
                            if j["prompt_tmp"].exists():
                                j["prompt_tmp"].unlink()
                        except OSError:
                            pass
                    else:
                        kept.append(j)
                RENDER_QUEUE[:] = kept
                return self._send_json({"ok": True, "removed": before - len(RENDER_QUEUE), "queue_len": len(RENDER_QUEUE)})

        if path == "/api/queue/clear":
            with STATE_LOCK:
                for j in RENDER_QUEUE:
                    try:
                        if j["prompt_tmp"].exists():
                            j["prompt_tmp"].unlink()
                    except OSError:
                        pass
                RENDER_QUEUE.clear()
            return self._send_json({"ok": True, "queue_len": 0})

        if path == "/api/render":
            global QUEUE_COUNTER
            checkpoint = (payload.get("checkpoint") or "").strip()
            prompt = (payload.get("prompt") or "").strip()
            if not checkpoint:
                return self._send_json({"error": "Checkpoint seçmelisin."}, 400)
            if not prompt:
                return self._send_json({"error": "Prompt boş olamaz."}, 400)

            with STATE_LOCK:
                QUEUE_COUNTER += 1
                job_id = QUEUE_COUNTER

            frames = int(payload.get("frames") or 124)
            is_still = frames <= 1
            ext = ".png" if is_still else ".mp4"
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            custom_name = re.sub(r"[^a-zA-Z0-9._-]", "_", (payload.get("filename") or "").strip())
            if custom_name:
                if not custom_name.lower().endswith(ext):
                    custom_name += ext
                out_path = OUTPUT_DIR / custom_name
                if out_path.exists() or any(j["out_path"] == out_path for j in RENDER_QUEUE):
                    out_path = OUTPUT_DIR / f"{Path(custom_name).stem}_{stamp}_{job_id}{ext}"
            else:
                out_path = OUTPUT_DIR / f"tela_{stamp}_{job_id}{ext}"

            prompt_tmp = Path(tempfile.gettempdir()) / f"tela_prompt_{stamp}_{job_id}.txt"
            prompt_tmp.write_text(prompt, encoding="utf-8")

            prev_q = int(payload.get("preview_quality") or 50)
            prev_q = max(10, min(100, prev_q))
            prev_scale = round(0.5 + ((prev_q - 10) / 90.0) * 3.5, 2)
            cmd = [str(TELA_EXE), "render", "--checkpoint", checkpoint, "--preview", "on", "--preview-scale", str(prev_scale)]

            loras = payload.get("loras") or []
            valid_loras = [l for l in loras if (l.get("path") or "").strip()]
            if not valid_loras:
                cmd += ["--lora", "none"]
            else:
                for l in valid_loras:
                    lpath = l["path"].strip()
                    strength = str(l.get("strength", "1.0")).strip()
                    mode = (l.get("mode") or "fold").strip()
                    spec = f"{lpath}:{strength}:{mode}" if mode else f"{lpath}:{strength}"
                    cmd += ["--lora", spec]

            sampler = (payload.get("sampler") or "lcm").strip()
            cmd += ["--sampler", sampler]

            knots = (payload.get("knots") or "").strip()
            steps = str(payload.get("steps") or "").strip()
            if knots:
                cmd += ["--knots", knots]
            elif steps:
                cmd += ["--steps", steps]

            cfg = str(payload.get("cfg") or "").strip()
            if cfg:
                cmd += ["--cfg", cfg]

            shift = (payload.get("shift") or "").strip()
            if shift:
                cmd += ["--shift", shift]

            size = (payload.get("size") or "1344x768").strip()
            cmd += ["--size", size, "--frames", str(frames)]

            seed = str(payload.get("seed", "-1")).strip()
            cmd += ["--seed", seed if seed else "-1"]

            audio = (payload.get("audio") or "generate").strip()
            if not is_still:
                cmd += ["--audio", audio]
            else:
                cmd += ["--image-vae", "auto"]

            quant_dit = (payload.get("quant_dit") or "").strip()
            if quant_dit and quant_dit != "auto":
                cmd += ["--quant", f"dit={quant_dit}"]

            quant_text = (payload.get("quant_text") or "auto").strip()
            if quant_text and quant_text != "auto":
                cmd += ["--quant", f"text={quant_text}"]

            vram_budget = (payload.get("vram_budget") or "12gb").strip()
            ram_budget = (payload.get("ram_budget") or "12gb").strip()
            spill_dir = (payload.get("spill_dir") or str(SPILL_DIR)).strip()

            if vram_budget:
                cmd += ["--vram-budget", vram_budget]
            if ram_budget:
                cmd += ["--ram-budget", ram_budget]
            if spill_dir:
                cmd += ["--spill-dir", spill_dir]

            refs = payload.get("refs") or []
            for r in refs:
                rpath = (r.get("path") or "").strip()
                if not rpath:
                    continue
                rsize = (r.get("size") or "").strip()
                cmd += ["--ref", f"{rpath}:{rsize}" if rsize else rpath]

            first_frame = (payload.get("first_frame") or "").strip()
            if first_frame:
                cmd += ["--first-frame", first_frame]
            last_frame = (payload.get("last_frame") or "").strip()
            if last_frame:
                cmd += ["--last-frame", last_frame]

            prompt_neg = (payload.get("prompt_neg") or "").strip()
            if prompt_neg:
                cmd += ["--prompt-neg", prompt_neg]

            cmd += ["--prompt", f"@{prompt_tmp}", "-o", str(out_path)]

            job = {
                "id": job_id,
                "cmd": cmd,
                "out_path": out_path,
                "output_name": out_path.name,
                "prompt_tmp": prompt_tmp,
                "prompt_preview": prompt.replace("\n", " ")[:60],
                "size": size,
                "frames": frames,
                "warm_mode": bool(payload.get("warm_mode")),
                "meta": {
                    "checkpoint": checkpoint,
                    "loras": valid_loras,
                    "prompt": prompt,
                    "size": size,
                    "frames": frames,
                    "audio": audio,
                    "seed": seed,
                    "sampler": sampler,
                    "steps": steps,
                    "knots": knots,
                    "cfg": cfg,
                    "shift": shift,
                    "vram_budget": vram_budget,
                    "ram_budget": ram_budget,
                    "quant_dit": quant_dit,
                    "refs": refs,
                    "first_frame": first_frame,
                    "last_frame": last_frame,
                    "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                },
            }

            with STATE_LOCK:
                if JOB_STATE["running"]:
                    RENDER_QUEUE.append(job)
                    pos = len(RENDER_QUEUE)
                    JOB_STATE["logs"].append(f"Sıraya eklendi (#{pos}): {out_path.name}")
                    return self._send_json({"ok": True, "queued": True, "position": pos, "output": out_path.name})
                else:
                    launch_job_locked(job)
                    return self._send_json({"ok": True, "queued": False, "output": out_path.name})

        self.send_error(404, "Not Found")


def main():
    server = ThreadingHTTPServer((HOST, PORT), PanelHandler)
    print(f"==================================================")
    print(f"  Sfumato Tela Studio Paneli Hazir!")
    print(f"  Adres: http://{HOST}:{PORT}")
    print(f"  Ciktilar: {OUTPUT_DIR}")
    print(f"  Kapatmak icin Ctrl+C veya bu pencereyi kapat.")
    print(f"==================================================")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_warm_server()
        server.server_close()


if __name__ == "__main__":
    main()
