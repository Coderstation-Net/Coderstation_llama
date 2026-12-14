# CODERSTATION — Local LLM Inference

<img width="1917" height="976" alt="image" src="https://github.com/user-attachments/assets/9c19ce61-da04-493c-9539-b9c4dbb66e6b" />

Your intelligent, fully offline AI assistant for coding, problem-solving, and everyday productivity. Powered by a native PHP-based inference engine (PHP FFI + `llama.cpp`), **CODERSTATION** delivers fast, reliable, and context-aware responses directly on your local machine, with no cloud dependency, no internet connection required, and complete control over your data.

---, 

## Features

- **100% Private & Offline** — All inference runs locally on your hardware with zero external API calls.
- **Native PHP Inference Engine** — Uses PHP FFI to interface directly with `llama.dll` and `ggml.dll` via a resident background worker (`backend/infer.php`).
- **GPU & CPU Acceleration** — Supports NVIDIA CUDA (`ggml-cuda.dll`), Vulkan (`ggml-vulkan.dll`), and multi-threaded CPU inference, with an in-app **CPU / GPU** toggle.
- **Real-Time Streaming (SSE)** — Streams tokens live to the chat interface with tokens-per-second metrics and one-click stop generation.
- **Rich Chat UI** — Clean, responsive light theme with Markdown formatting, syntax-ready code blocks with one-click copy buttons, and persistent local chat history.
- **Automatic Memory Management** — Keeps the model warm in memory for fast follow-up replies and automatically unloads it after a configurable idle timeout (or manually via **Unload Model**).
- **Centralized Configuration** — All model, sampling, hardware, and lifecycle parameters are managed in a single `backend/configuration.php` file.

---

## Project Structure

```text
coderstation-llama/
├── index.php                  # Root entry point (redirects to frontend/)
├── frontend/                  # Web UI (HTML, CSS, JS)
│   ├── index.html
│   ├── css/styles.css
│   ├── js/app.js
│   └── images/coderstation.png
├── backend/                   # PHP API, FFI wrapper, and inference worker
│   ├── api.php                # REST & SSE streaming endpoint (status, chat, unload)
│   ├── infer.php              # Resident background GPU/CPU inference worker
│   ├── LlamaChat.php          # PHP FFI bindings for llama.cpp / ggml
│   ├── helpers.php            # Shared config loader and helper utilities
│   └── configuration.php      # Centralized application settings
├── libraries/                 # llama.cpp & ggml shared libraries (.dll)
└── models/                    # Local GGUF model files (*.gguf)
```

---

## Requirements

- **PHP 8.1+** with the **FFI** extension enabled (`extension=ffi`, `ffi.enable=true`)
- **Web Server** (e.g., Laragon, Apache, Nginx, or PHP built-in server)
- **llama.cpp binaries** placed in `libraries/`:
  - Required: `llama.dll`, `ggml.dll`, `ggml-base.dll`, and CPU backend DLLs
  - Optional (GPU): `ggml-cuda.dll` (NVIDIA) and/or `ggml-vulkan.dll` (AMD / Intel / NVIDIA)
- **GGUF Model** placed in `models/` (default: `Llama-3.2-3B-Instruct-Q4_K_M.gguf`)
-    Download the `Llama-3.2-3B-Instruct-Q4_K_M.gguf` model from the link below and place the download file inside the application's designated Model folder.
  
      **Download Link:** https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf
                         https://www.mediafire.com/file/1qfbmrkkko1npad/lite-llama.zip/file
                          
---

## Quick Start

1. **Clone the repository** into your web server root (e.g. `Laragon/www/coderstation-llama`):
   ```bash
   git clone https://github.com/your-username/coderstation-llama.git
   cd coderstation-llama
   ```

2. **Enable PHP FFI** in your `php.ini`:
   ```ini
   extension=ffi
   ffi.enable=true
   ```

3. **Add `llama.cpp` DLLs** to the `libraries/` folder and place your `.gguf` model file inside the `models/` folder.

4. **Review settings** in `backend/configuration.php` (set `model` to match your `.gguf` filename).

5. **Open the application** in your browser:
   - Via Laragon / Apache: `http://localhost/coderstation-llama/` (automatically redirects to `frontend/`)
   - Or using PHP's built-in server:
     ```bash
     php -d extension=ffi -d ffi.enable=true -S localhost:8000
     ```
     Then open `http://localhost:8000`.

---

## Configuration

All default settings are defined in `backend/configuration.php`:

| Key | Default | Valid Range / Options | Description |
| :--- | :--- | :--- | :--- |
| `model` | `'Llama-3.2-3B-Instruct-Q4_K_M.gguf'` | Any `*.gguf` in `models/` | Model file to load |
| `default_device` | `'gpu'` | `'gpu'`, `'cpu'` | Default compute device |
| `gpu_backend` | `'auto'` | `'auto'`, `'cuda'`, `'vulkan'`, `'cpu'` | Preferred GPU backend |
| `gpu_layers` | `99` | `0` – `200` | Layers offloaded to GPU (`0` = CPU only) |
| `fast_mode` | `true` | `true`, `false` | Skip `<think>` blocks on Qwen3 models |
| `max_tokens` | `928` | `1` – `4096` | Max tokens generated per reply |
| `temperature` | `0.7` | `0.0` – `2.0` | Sampling randomness |
| `top_p` | `0.9` | `0.0` – `1.0` | Nucleus sampling threshold |
| `top_k` | `40` | `0` – `200` | Top-K sampling pool (`0` = disabled) |
| `ctx_size` | `2048` | `512` – `16384` | Context window size in tokens |
| `threads` | `0` | `0` – `64` | CPU thread count (`0` = auto-detect) |
| `system_prompt` | `'You are a helpful, concise assistant.'` | Any string | Default system prompt |
| `idle_unload_seconds` | `300` | `30` – `86400` | Idle seconds before unloading model |
| `request_timeout_seconds` | `300` | `30` – `3600` | Max seconds per generation request |
| `status_poll_interval_ms` | `3000` | `1000` – `60000` | Frontend status poll interval (ms) |

---

## License

Copyright © 2023-2026 **CODERSTATION**. All Rights Reserved.
