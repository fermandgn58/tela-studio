# Tela Studio

A **zero-dependency, zero-VRAM-overhead** web studio for [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela) and MiniMax H3 video generation.

Built with **pure Python stdlib + a single HTML file** — no PyTorch, no Node.js, no extra GPU memory consumed by the UI.

![Tela Studio 10s Demo](assets/demo.gif)

---

## Features

- **0 MB Extra VRAM:** Runs on Python's standard library (`http.server`) and a single `index.html`. Every megabyte of VRAM stays available for `tela`.
- **Zero-Copy ComfyUI Model Sharing:** Automatically discovers your existing `COMFYUI_MODELS` checkpoints and LoRAs without duplicating multi-gigabyte files.
- **Smart Model & LoRA Badges:** Automatically tags checkpoints (`NVFP4`, `INT8`, `4-bit`, image/video) and color-codes LoRAs (`Turbo`, `Enhancer`, `uncon`) with suggested weights and quick ON/OFF toggles.
- **Live Step Preview (Kitty/ANSI → PNG):** Decodes `tela`'s live terminal preview directly in the browser with adjustable preview quality (`10%–100%`) and live `s/step` telemetry.
- **Render Queue + Multi-Variation (`x1/x2/x3/x5`) + Warm Engine (`tela serve`):** Queue batch variations and keep weights hot in VRAM across consecutive renders.
- **Auto H3 Prompt (Local GGUF + Vision `mmproj`):** Expands short ideas and reference images into structured MiniMax H3 (`T2VA` / `Ref2VA`) prompts via local `llama-server`, with toggleable custom instructions.
- **VLC-Style Gallery:** Restore generation parameters (`↩ Settings`), continue from the last frame (`➡ First Frame` / `➡ Ref 1`), concatenate multiple clips (`🎞 Merge`), or archive & clear outputs.
- **Modular Drag-and-Drop Layout:** Detach, move, resize, swap columns, and lock panels to fit your workflow.
- **Bilingual UI (`EN / TR`):** English by default with a one-click `EN / TR` toggle in the top bar.

---

## Quick Start

### Prerequisites
- **Python 3.10+** (standard library only; `Pillow` is optional for faster reference image resizing)
- **`tela` binary** (`sfumato-ai/tela`) available in your `PATH`, in `./bin/tela[.exe]`, or configured via `TELA_EXE`
- *(Optional)* **`llama-server`** (from `llama.cpp`) for local Auto H3 Prompt generation

### Windows
```bat
git clone https://github.com/fermandgn58/tela-studio.git
cd tela-studio
start.bat
```

### Linux / macOS
```bash
git clone https://github.com/fermandgn58/tela-studio.git
cd tela-studio
chmod +x start.sh
./start.sh
```

Then open **`http://127.0.0.1:8788`** in your browser.

---

## Configuration (Environment Variables)

Copy `.env.example` to `.env` (or export variables in your shell) to override auto-detected paths:

| Variable | Description | Default |
|---|---|---|
| `TELA_EXE` | Path to `tela` executable | `tela` in `PATH` or `./bin/tela[.exe]` |
| `TELA_MODELS` | Tela models folder (checkpoints, NVFP4) | `./models` |
| `COMFYUI_MODELS` | Existing ComfyUI `models` folder (zero-copy) | Auto-detected (`~/ComfyUI/models`, etc.) |
| `TELA_OUTPUT_DIR` | Output folder for rendered videos | `./outputs` |
| `TELA_SPILL_DIR` | Spill cache folder for NVMe streaming | `./spill` |
| `TELA_LLM_DIRS` | Extra GGUF LLM folders (`;` Win / `:` Unix) | Auto-scans `TELA_MODELS/llm`, `COMFYUI_MODELS/LLM`, `~/.lmstudio/models` |
| `LLAMA_SERVER_EXE` | Path to `llama-server` binary | `llama-server` in `PATH` |
| `TELA_UNCENSORED_ONLY` | Set `1` to filter only uncensored GGUF models | `0` |
| `TELA_HOST` | Bind address | `127.0.0.1` |
| `TELA_PORT` | Web UI port | `8788` |

---

## Türkçe Özet

**Tela Studio**, `sfumato-ai/tela` motoru için geliştirilmiş **sıfır bağımlılıklı ve 0 MB ekstra VRAM tüketen** web arayüzüdür. Mevcut ComfyUI `models` klasörünüzü kopyalamadan tanır, terminal canlı önizlemesini tarayıcıda gösterir, yerel GGUF + Vision modelleriyle otomatik H3 prompt üretir ve VLC tarzı galerisiyle klip birleştirme / son kareden devam etme imkânı sunar. Sağ üstteki `🌐 TR / EN` butonuyla tek tıkta Türkçe arayüze geçebilirsiniz.

---

## License

MIT — see [LICENSE](LICENSE).
