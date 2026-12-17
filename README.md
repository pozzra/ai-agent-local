# Profacernal

A chat and coding app with **Local Ollama chat** and **local Tiny-SD image generation** in the browser. The native desktop app and CLI also support OpenRouter.

**Created by Profacernal · API by Profacernal LLM**

The browser app sends chat to local Ollama and uses a Python image worker; it does not send chat or image prompts to a hosted AI API. On a remotely hosted website, each visitor's browser connects to Ollama on that visitor's own computer. The image worker remains on the Profacernal LLM host.

No build step or Node package dependencies. The browser app uses Node.js for its local APIs. Image generation additionally uses the optional Python dependencies in `image-requirements.txt`.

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

The browser and desktop app discover models installed by Ollama. In the browser chat picker, Ollama models marked with the `completion` capability are eligible for chat; decision-only and other non-chat models remain installed but are disabled there, and Auto chooses a chat-capable model. When the CLI finds no local models in an interactive terminal, it asks before downloading the same recommended model. Browser text chat uses local Ollama; image requests use Tiny-SD. You can also use the CLI with an installed model without an API key:

```powershell
python .\rxaa_cli.py --provider ollama --root "C:\path\to\your\project"
```

Local mode depends on Ollama running, models being downloaded, and your PC's available hardware. Auto prefers a general chat model for ordinary questions and a coder model for coding requests; decision-only and MCP tool models are not used for text chat. Explicit image prompts go to the Tiny-SD image worker on the RXAA LLM host.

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

The standalone Python CLI provides an interactive coding workflow without requiring Qt. Its terminal dashboard is branded **Profacernal LLM**, shows the project/model/file status, and offers quick-start commands:

```powershell
$env:RXAA_OPENROUTER_API_KEY = "your-openrouter-key"
python .\rxaa_cli.py --root "C:\path\to\your\project"
```

Use `/files` to list project files, `/add src/app.py` to share a file with the AI, then describe the code task. The CLI previews proposed diffs; use `/apply` and confirm `y` before it writes, or use `/discard`. `/model <id>` selects a model from the selected provider; Auto is the default. The CLI does not execute shell commands. Only selected files can be proposed for editing, and stale-file checks protect changes made locally while a proposal is pending. Project context is sent directly to the selected provider.

## Quick start

```bash
npm start
```

Then open **http://localhost:5173**.

You can also open `index.html` directly in a browser, but a local server gives you a stable URL and reliable key storage.

## API key

The native desktop app and CLI read `RXAA_OPENROUTER_API_KEY` from the current Windows user environment when they start. The browser app no longer has an OpenRouter key setting or hosted-model mode; it uses local Ollama and Tiny-SD only. On startup, it removes any previously saved OpenRouter key from browser local storage.

## OpenRouter models (native desktop app and CLI)

- **Discovery** — the native clients call `https://openrouter.ai/api/v1/models` and filter to models where input/output pricing is zero and the output is text.
- **Ranking** — free models get a capability score from their family and context window. Auto mode tries the top models first.
- **Vision-aware** — models that accept image input are marked **Vision**. Auto mode only picks them when a chat contains an image.
- **Failover** — if a model returns a model-specific `429`, `404`, `402`, or a `5xx`, Auto mode moves to the next free model (up to 4 attempts). An account-wide `free-models-per-day` quota imposed by OpenRouter stops retries because other free models share that quota.
- **Cache** — the last good model list is cached for 30 minutes so the app still works if a refresh fails.

Local Ollama model discovery lists models already installed on the machine. Auto mode can try installed models, but model capabilities (including image input) depend on the chosen model.

## Features

- Streaming replies with a stop button (`Esc`)
- Local Ollama browser chat; OpenRouter or Ollama in the native desktop app and CLI
- Searchable Ollama model catalog with explicit per-model downloads
- Automatic selection and failover across installed local Ollama models
- Task-aware Auto selection for general chat and coding prompts
- Local Segmind Tiny-SD image generation, including first-use model download
- Claude-inspired warm, minimal interface with a serif greeting
- **Light, dark, and system themes** — switch from Settings or the header toggle
- **Image and file attachments** — pick, paste, or drag files into the composer
  - Images are downscaled in the browser and sent as vision input
  - Text and code files are attached to your message
- No hosted AI key; image prompts run through the local model worker from the browser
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
| `package.json` | `npm start` script |
| `local_image_model.py` | Tiny-SD download, status, and image-generation worker |
| `desktop_app.py` | Native PySide6 desktop chat client |
| `rxaa_cli.py` | Standalone interactive coding CLI |
| `project_tools.py` | Shared project context, validation, and safe apply helpers |
| `requirements.txt` | Desktop app dependency |
| `image-requirements.txt` | Optional local image-generation dependencies |
| `start-desktop.bat` | Windows desktop launcher |

## Notes and troubleshooting

- **OpenRouter errors** — OpenRouter is available in the native desktop app and CLI, not the browser app.
- **Ollama unavailable or no local models** — start Ollama, then use **Download recommended model** in the app or run `ollama pull qwen2.5-coder:3b`; refresh the model list afterward.
- **Ollama website requests fail** — for a remote website, configure Ollama's `OLLAMA_ORIGINS` with the exact site origin, restart Ollama, and allow browser local-network access. Opening `http://localhost:5173` uses the local app-server proxy instead.
- **Image runtime unavailable** — install the optional dependencies with `python -m pip install -r image-requirements.txt`, restart the app, and check model status.
- **Image generation is slow** — Tiny-SD currently runs on CPU and creates 512 × 512 images; generation may take several minutes.
- **Image not accepted in chat** — in Local Ollama mode, use a model that supports image input.
- Large images are downscaled to about 1400 px and re-encoded as JPEG; attachments are capped at 6 files, 12 MB per image, and 256 KB per text file.
