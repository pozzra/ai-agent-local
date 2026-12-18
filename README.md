# Profacernal

A chat and coding app with **Local Ollama** or **Groq Cloud chat** and **local Tiny-SD image generation** in the browser. The native desktop app and CLI also support OpenRouter.

**Created by Profacernal · API by Profacernal LLM**

Choose Local Ollama to keep chat on your computer, or Groq Cloud to send chat to Groq through a server-side API proxy. The browser never receives the Groq API key. Image generation uses the Python Tiny-SD worker.

No build step or Node package dependencies. The browser app uses Node.js for its local APIs. Image generation additionally uses the optional Python dependencies in `image-requirements.txt`.

## Deploy to Vercel

Import this repository into Vercel with the project root as the **Root Directory**. No build command is required. To use Groq, configure `GROQ_API_KEY` in the Vercel project's Environment Variables and redeploy. The serverless API proxy uses this key for model discovery and streamed chat. Protect a public deployment with access controls and usage limits: anyone who can reach the proxy may consume your Groq quota. Visitors using Local Ollama still need Ollama on their own computer and must allow the deployed site's exact origin in `OLLAMA_ORIGINS`, as described below. Tiny-SD image generation uses a local Python worker and is available when running the Node server locally, but is not available on Vercel serverless hosting.

When a visitor opens the hosted app, it checks that visitor's Ollama automatically. If it cannot connect, the settings panel opens with the official Ollama installer link and setup steps. The browser cannot silently install or restart desktop software, so visitors must approve installation and restart Ollama themselves.

## Native Qt desktop app

The optional native desktop client is written in Python with PySide6 (Qt 6). Its coding workspace includes a project explorer with visible AI-context files, OpenRouter or Local Ollama model discovery, Auto model selection and failover, chat, dark/light themes, and model-data JSON export. Use **Open project folder** to connect a local project, then **Choose AI context files** to select source files. Turn on **Review code edits** to request code changes as a diff. The desktop app only writes proposed changes after you review and confirm them; it only accepts edits to files you selected, and rejects files changed on disk since they were read.

Project context is limited to UTF-8 text/source files (48 KB per file, 128 KB total). Secret-like filenames and generated/dependency folders are excluded. Selected file contents and your prompt are sent to the selected provider (OpenRouter or your local Ollama service), so choose files accordingly. The project folder is remembered locally, but files must be selected again when the app restarts.

On Windows, install and launch it from PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python desktop_app.py
```

After setup, you can also launch it with `start-desktop.bat`.

The desktop app reads `RXAA_OPENROUTER_API_KEY` from the current Windows user environment first, then falls back to its application settings. Restart the app after setting the variable. Use a dedicated, limited key on a shared device.

## Local Ollama mode

Install Ollama and start its local service. In the browser app, **Browse Ollama model catalog** searches Ollama’s public library; choose a size and click **Download** to install it locally. Downloads are never automatic and may use several GB. Delete an installed model from the local model list or its catalog card; the app asks for confirmation before removing its local files. When opened at `http://localhost:5173`, the app server proxies Ollama requests to Ollama on that same computer. Direct `file://` mode cannot browse the catalog or manage models. If no model is installed, **Download recommended model** installs Qwen 2.5 Coder (about 1.9 GB). The app shows progress and refreshes the installed-model list when a download finishes. You can also install a model yourself:

```powershell
ollama pull qwen2.5-coder:3b
```

The browser and desktop app discover models installed by Ollama. In the browser chat picker, Ollama models marked with the `completion` capability are eligible for chat; decision-only and other non-chat models remain installed but are disabled there, and Auto chooses a chat-capable model. When the CLI finds no local models in an interactive terminal, it asks before downloading the same recommended model. The browser checks local Ollama first; if Ollama is unavailable or has no chat-capable model, it automatically switches to Groq Cloud when `GROQ_API_KEY` is configured on the server. Chat messages then go to Groq. Image requests use Tiny-SD. You can also use the CLI with an installed model without an API key:

```powershell
python .\rxaa_cli.py --provider ollama --root "C:\path\to\your\project"
```

Local mode depends on Ollama running, models being downloaded, and your PC's available hardware. Auto prefers a general chat model for ordinary questions and a coder model for coding requests; decision-only and MCP tool models are not used for text chat. Explicit image prompts go to the Tiny-SD image worker on the RXAA LLM host.

## Groq Cloud mode

The browser app can discover available Groq chat models and stream chat through the local Node server or the Vercel API routes. Select **Groq Cloud** under Settings → AI mode. Configure the key only on the server; do not paste it into browser settings, source files, or chat messages.

For local use on Windows, set `GROQ_API_KEY` in your user environment (for example, in Windows Environment Variables), then restart the terminal and app:

```powershell
npm start
```

For Vercel, add `GROQ_API_KEY` under Project Settings → Environment Variables, then redeploy. Chat messages and attachments sent in Groq mode are processed by Groq and may count against your account limits. Local Ollama remains available as an alternative.

### Remote website users

When the app is opened from a website or HTTPS Dev Tunnel, chat, model discovery, downloads, and deletion connect from the browser directly to Ollama at `127.0.0.1:11434` on that visitor's computer. Each visitor needs their own Ollama installation and downloaded models; their chat prompts are not sent through the website host's Ollama proxy. Browsers require Ollama to allow the exact website origin. On Windows, set the origin for the current user, replacing it with the website's origin (scheme and host only):

```powershell
[Environment]::SetEnvironmentVariable("OLLAMA_ORIGINS", "https://your-site.example", "User")
```

Then fully quit and restart Ollama. If the browser asks for local-network access, allow it for the site. Only allow origins you trust; do not use `*`. If the browser cannot connect, open RXAA LLM on the same computer at `http://localhost:5173`. Image generation still runs on the RXAA LLM host.

## Local image generation

Profacernal LLM uses [Segmind Tiny-SD](https://huggingface.co/segmind/tiny-sd), a text-to-image Diffusers model. Install the optional Python runtime once:

```powershell
.\.venv\Scripts\python.exe -m pip install -r image-requirements.txt
```

In Profacernal LLM, click the image button and choose **Download model** (about 1.1 GB), or ask the chat to create an image and the first request downloads it automatically. Image prompts and generated files stay on the Profacernal LLM host. In localhost mode, that is this PC. The current worker saves generated images under `%LOCALAPPDATA%\RXAA LLM\generated-images` on the host.

The worker currently runs inference on the CPU for compatibility; on slower PCs, generation can take several minutes. This mode does not require an external image runtime, checkpoint selection, or CORS configuration. Tiny-SD is licensed under CreativeML OpenRAIL-M; review its model card and license before using generated outputs.

## Terminal coding assistant

The standalone Python CLI provides a Claude Code–style interactive coding workflow without requiring Qt. It uses local Ollama by default; prompts and selected source files go to the Ollama service on this computer. No hosted Claude service or API key is needed. It shows the project, model, and file status, and offers quick-start commands:

```powershell
ollama pull qwen2.5-coder:3b
python .\rxaa_cli.py --root "C:\path\to\your\project"
```

Use `/files` to list project files, `/add src/app.py` to share a file with the AI, then describe the code task. The CLI previews proposed diffs; use `/apply` and confirm `y` before it writes, or use `/discard`. `/model <id>` selects an installed local model; Auto is the default. The CLI does not execute shell commands. Only selected files can be proposed for editing, and stale-file checks protect changes made locally while a proposal is pending. To work on a different project, run the command from that folder or pass its path with `--root`.

You can also run the CLI from this project with `npm run cli -- --root "C:\\path\\to\\your\\project"`. The existing OpenRouter mode remains available only when explicitly requested with `--provider openrouter`.

## Quick start

```bash
npm start
```

Then open **http://localhost:5173**.

You can also open `index.html` directly in a browser, but a local server gives you a stable URL and reliable key storage.

## API keys

The browser's Groq mode reads `GROQ_API_KEY` only on the server. The native desktop app and CLI read `RXAA_OPENROUTER_API_KEY` from the current Windows user environment when they start. Never commit API keys or expose them in browser code. If a key has been shared publicly, revoke it and create a replacement.

## OpenRouter models (native desktop app and CLI)

- **Discovery** — the native clients call `https://openrouter.ai/api/v1/models` and filter to models where input/output pricing is zero and the output is text.
- **Ranking** — free models get a capability score from their family and context window. Auto mode tries the top models first.
- **Vision-aware** — models that accept image input are marked **Vision**. Auto mode only picks them when a chat contains an image.
- **Failover** — if a model returns a model-specific `429`, `404`, `402`, or a `5xx`, Auto mode moves to the next free model (up to 4 attempts). An account-wide `free-models-per-day` quota imposed by OpenRouter stops retries because other free models share that quota.
- **Cache** — the last good model list is cached for 30 minutes so the app still works if a refresh fails.

Local Ollama model discovery lists models already installed on the machine. Auto mode can try installed models, but model capabilities (including image input) depend on the chosen model.

## Features

- Streaming replies with a stop button (`Esc`)
- Local Ollama or Groq browser chat; OpenRouter or Ollama in the native desktop app and CLI
- Searchable Ollama model catalog with explicit per-model downloads
- Automatic selection and failover across installed local Ollama models
- Task-aware Auto selection for general chat and coding prompts
- Local Segmind Tiny-SD image generation, including first-use model download
- Claude-inspired warm, minimal interface with a serif greeting
- **Light, dark, and system themes** — switch from Settings or the header toggle
- **Image and file attachments** — pick, paste, or drag files into the composer
  - Images are downscaled in the browser and sent as vision input
  - Text and code files are attached to your message
- Groq API keys remain server-side; local Ollama chat does not use a hosted AI key
- Custom AI emblem used for the brand, assistant, and favicon
- Sidebar with local chat history, new chat, and settings
- Model picker with context sizes and Vision badges, plus a temperature slider
- Lightweight, safe Markdown rendering (code blocks, lists, links)
- Chat history, attachments, and settings saved locally
- Responsive layout with a mobile sidebar drawer

## Files

| File | Purpose |
| --- | --- |
| `index.html` | App shell, theme bootstrap, and layout |
| `styles.css` | Light/dark themes and responsive styling |
| `app.js` | Local model discovery, Tiny-SD image generation, themes, attachments, chat |
| `server.js` | Static server, Ollama proxy, and local image-worker API |
| `api/groq/` | Groq model discovery and streaming chat API |
| `package.json` | `npm start` script |
| `local_image_model.py` | Tiny-SD download, status, and image-generation worker |
| `desktop_app.py` | Native PySide6 desktop chat client |
| `rxaa_cli.py` | Standalone interactive coding CLI |
| `project_tools.py` | Shared project context, validation, and safe apply helpers |
| `requirements.txt` | Desktop app dependency |
| `image-requirements.txt` | Optional local image-generation dependencies |
| `start-desktop.bat` | Windows desktop launcher |

## Notes and troubleshooting

- **Groq unavailable** — set `GROQ_API_KEY` on the local server or in Vercel project settings, then restart/redeploy.
- **OpenRouter errors** — OpenRouter is available in the native desktop app and CLI, not the browser app.
- **Ollama unavailable or no local models** — start Ollama, then use **Download recommended model** in the app or run `ollama pull qwen2.5-coder:3b`; refresh the model list afterward.
- **Ollama website requests fail** — for a remote website, configure Ollama's `OLLAMA_ORIGINS` with the exact site origin, restart Ollama, and allow browser local-network access. Opening `http://localhost:5173` uses the local app-server proxy instead.
- **Image runtime unavailable** — install the optional dependencies with `python -m pip install -r image-requirements.txt`, restart the app, and check model status.
- **Image generation is slow** — Tiny-SD currently runs on CPU and creates 512 × 512 images; generation may take several minutes.
- **Image not accepted in chat** — in Local Ollama mode, use a model that supports image input.
- Large images are downscaled to about 1400 px and re-encoded as JPEG; attachments are capped at 6 files, 12 MB per image, and 256 KB per text file.
