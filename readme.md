# Vani-Setu— Real-Time Speech Translation Multi-Agent System

> **English → Hindi live speech translation powered by 4 AI agents coordinated through 6 Model Context Protocol (MCP) servers.**

---

## Table of Contents

1. [What this system does](#what-this-system-does)
2. [System architecture overview](#system-architecture-overview)
3. [How the pipeline works — step by step](#how-the-pipeline-works--step-by-step)
4. [File structure and function of each file](#file-structure-and-function-of-each-file)
5. [Models used and why](#models-used-and-why)
6. [System requirements](#system-requirements)
7. [Setup and installation](#setup-and-installation)
8. [How to run](#how-to-run)
9. [How to use the app](#how-to-use-the-app)
10. [Troubleshooting](#troubleshooting)
11. [Research alignment](#research-alignment)

---

## What this system does

Vani-Setu lets you speak in **English** into your laptop microphone and hear the translation played back in **Hindi** — all within a simple web interface running on your browser.

Under the hood, your speech passes through a chain of four specialised AI agents:

```
Your voice (English)
      ↓
 [ASR Agent]  — transcribes speech to English text
      ↓
 [NMT Agent]  — translates English text to Hindi text
      ↓
 [TTS Agent]  — converts Hindi text to spoken audio
      ↓
 [Eval Agent] — scores quality and logs metrics
      ↓
Hindi speech played back in browser
```

These agents do not call each other directly. Instead, every agent reads from and writes to **six MCP (Model Context Protocol) servers** that manage shared context, dialogue memory, bilingual glossaries, speaker profiles, quality control, and fault tolerance. This design is what makes the system modular, reliable, and research-aligned.

---

## System architecture overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        Streamlit UI (app.py)                     │
└────────────────────────────┬────────────────────────────────────┘
                             │ calls
┌────────────────────────────▼────────────────────────────────────┐
│               Pipeline Orchestrator (orchestrator.py)            │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │                    6 MCP SERVERS                          │   │
│  │                                                           │   │
│  │  1. Audio Preprocessing  → noise suppress, VAD, normalise│   │
│  │  2. Quality Gate         → ASR confidence check + retry  │   │
│  │  3. Shared Context       → dialogue history + term locks │   │
│  │  4. Bilingual Context    → EN→HI glossary + alignment    │   │
│  │  5. Speaker Profile      → speaking rate + gender        │   │
│  │  6. Resilience Proxy     → timeout + fallback routing    │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │                     4 AGENTS                              │   │
│  │                                                           │   │
│  │  1. ASR Agent       → Whisper small (CPU, int8)          │   │
│  │  2. NMT Agent       → Groq Llama 3.1 8B / Helsinki local │   │
│  │  3. TTS Agent       → MMS-TTS-HIN / gTTS fallback        │   │
│  │  4. Evaluation Agent→ sacrebleu + jiwer metrics          │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

---

## How the pipeline works — step by step

When you press **Start Recording** in the app, this exact sequence runs:

| Step | What happens | MCP Server / Agent involved |
|------|-------------|----------------------------|
| 1 | Your microphone audio is recorded for up to N seconds | `sounddevice` in `audio_utils.py` |
| 2 | Audio is noise-suppressed, gain-normalised, and checked for speech presence | **MCP Server 1** — Audio Preprocessing |
| 3 | If no speech detected, pipeline stops with `no_speech` status | MCP Server 1 |
| 4 | Clean audio is sent to Whisper for English transcription with word-level confidence scores | **Agent 1** — ASR (Whisper small) |
| 5 | ASR output confidence is checked; low-confidence words are masked as `[unclear]`; retry triggered if needed | **MCP Server 2** — Quality Gate |
| 6 | Dialogue history and locked terminology are retrieved from memory | **MCP Server 3** — Shared Context |
| 7 | Verified EN→HI glossary terms are retrieved for prompt injection | **MCP Server 4** — Bilingual Context |
| 8 | English text + context + glossary are sent to Groq API (Llama 3.1 8B) for Hindi translation | **Agent 2** — NMT |
| 9 | Completed turn (English + Hindi pair) is written back to dialogue memory | **MCP Server 3** — Shared Context |
| 10 | Speaker characteristics (rate, gender) are retrieved | **MCP Server 5** — Speaker Profile |
| 11 | Hindi text is converted to spoken audio using MMS-TTS-HIN | **Agent 3** — TTS |
| 12 | Translation quality, latency, and confidence are scored and logged | **Agent 4** — Evaluation |
| 13 | Hindi audio plays automatically in the browser; text is displayed | Streamlit UI |

Every agent call in steps 4, 8, and 11 is wrapped by **MCP Server 6 (Resilience Proxy)** which enforces timeout limits and automatically switches to a fallback model if the primary model fails or is too slow.

---

## File structure and function of each file

```
rst_mas/
│
├── app.py
├── config.py
├── requirements.txt
├── .env.example
│
├── mcp_servers/
│   ├── __init__.py
│   ├── audio_preprocessing.py
│   ├── quality_gate.py
│   ├── shared_context.py
│   ├── bilingual_context.py
│   ├── speaker_profile.py
│   └── resilience_proxy.py
│
├── agents/
│   ├── __init__.py
│   ├── asr_agent.py
│   ├── nmt_agent.py
│   ├── tts_agent.py
│   └── evaluation_agent.py
│
├── pipeline/
│   ├── __init__.py
│   └── orchestrator.py
│
├── utils/
│   ├── __init__.py
│   └── audio_utils.py
│
└── logs/
    └── eval_log.jsonl          ← auto-created on first run
```

---

### Root level files

#### `app.py`
The Streamlit web application. This is the only file you interact with directly. It renders the browser UI with a record button, translation output panel, metrics dashboard, sidebar controls for term-locking and session management, and expandable panels for dialogue history and bilingual glossary. It loads the orchestrator once (cached) and calls `translate_speech()` on every recording.

#### `config.py`
Central configuration for the entire system. Contains all model names, device settings (`cpu` only — no CUDA), API keys loaded from `.env`, timeout budgets, MCP server parameters, audio settings, and evaluation flags. **If you want to change any model or threshold, this is the only file you need to edit.**

Key settings to know:
- `ASR_MODEL = "small"` — use `"base"` if Whisper small is too slow on your machine
- `NMT_PROVIDER = "groq"` — change to `"local"` to go fully offline
- `ASR_DEVICE = "cpu"` — do not change this; your machine has no CUDA GPU
- `MCP_LATENCY_BUDGET_MS = 10000` — realistic 10s budget for i5 CPU

#### `requirements.txt`
All Python package dependencies with minimum version pins. Install these after setting up your virtual environment.

#### `.env.example`
Template for your secret API keys. Copy this to `.env` and fill in your Groq API key. The app will not crash without a key but will fall back to the slower local Helsinki model.

---

### `mcp_servers/` — The 6 MCP Servers

These are the coordination layer of the system. No agent talks to another agent directly. All shared state flows through these servers.

#### `mcp_servers/__init__.py`
Exports all six server classes so the orchestrator can import them from one place with `from mcp_servers import ...`.

#### `mcp_servers/audio_preprocessing.py` — MCP Server 1
**What it does:** Receives raw microphone audio and prepares it for the ASR agent.

Three operations run in sequence:
- `noise_suppress()` — uses the `noisereduce` library to reduce background hiss and room noise using spectral subtraction. CPU-only, takes about 0.2 seconds on i5.
- `normalize_gain()` — peak-normalises audio to the −1..1 range so Whisper receives consistent input levels regardless of how loud or quiet you spoke.
- `is_speech()` — energy-based Voice Activity Detection using RMS amplitude. Returns `False` for silent recordings (e.g. you forgot to speak), which short-circuits the whole pipeline immediately. Uses energy threshold instead of `webrtcvad` to avoid Windows installation issues.

The `process()` method chains all three and returns a dict with the cleaned audio and a `has_speech` flag.

#### `mcp_servers/quality_gate.py` — MCP Server 2
**What it does:** Acts as a filter between the ASR agent and the NMT agent. Prevents garbled or uncertain transcriptions from being sent to the translator, which would waste an API call and produce nonsense Hindi output.

Three checks run:
- Empty transcript → reject immediately
- Very short (under 2 words) → pass without confidence check
- Low confidence score → trigger a single ASR retry, then pass with warning if still low

The `_clean_low_confidence_words()` method replaces individual words with probability below 0.4 with `[unclear]` before translation, so the NMT agent can skip or interpolate those words rather than hallucinate from them.

This directly addresses the **ASR error cascade gap** identified across Papers 2, 3, and 4 in the research survey.

#### `mcp_servers/shared_context.py` — MCP Server 3
**What it does:** The memory of the system. Stores the dialogue history (all previous turns in the current session), named entities, and terminology locks set by the user from the sidebar.

Key methods:
- `push_turn()` — adds a completed English+Hindi pair to the rolling history window (capped at 8 turns by default)
- `get_history_prompt()` — formats history as a text block injected into the NMT system prompt, so the translator knows what was already said. This makes pronouns and references translate correctly across turns.
- `lock_term()` / `get_locked_terms_prompt()` — enforces consistent translation for domain-specific words (e.g. always translate "hospital" as "अस्पताल" rather than a synonym)
- `clear()` — resets everything when user clicks "Clear context" in the sidebar

This server solves the **disconnected models problem** from Paper 5 (Krishnan 2025).

#### `mcp_servers/bilingual_context.py` — MCP Server 4
**What it does:** Stores a verified EN→HI glossary and provides it to the NMT agent as a prompt injection block. This is the novel MCP resource type proposed in the RST-MAS research paper — extending standard MCP resources with `source_lang`, `target_lang`, and `alignment_confidence` fields.

Pre-loaded with 35+ verified common English→Hindi translations covering greetings, navigation, numbers, and emergency terms. Users can add custom entries via `add_entry()` (called from the sidebar term-lock feature).

The `build_glossary_prompt()` method returns a compact text block formatted for injection into the NMT system prompt. Only terms with confidence ≥ 0.9 are included to avoid polluting the prompt.

#### `mcp_servers/speaker_profile.py` — MCP Server 5
**What it does:** Estimates speaker characteristics from the audio and stores them so the TTS agent can produce speech with a matching style.

Estimates three things from raw audio:
- **Speaking rate** — inferred from audio duration (short clips = faster speech)
- **Energy level** — from RMS amplitude (low/medium/high)
- **Gender estimate** — rough zero-crossing rate approach to estimate fundamental frequency. Female voices typically exceed 165Hz.

Note: full voice cloning (as originally designed with XTTS-v2) is not feasible on your i5 CPU with 12GB RAM. Instead, the `speaking_rate` estimate is passed to MMS-TTS as a speed parameter, giving a partial prosody match.

#### `mcp_servers/resilience_proxy.py` — MCP Server 6
**What it does:** Wraps every agent call with a timeout and automatic fallback. If the primary model takes too long or crashes, the fallback runs transparently without the user knowing.

Uses Python `threading` (not `asyncio`) for Windows compatibility. Each agent has its own timeout configured in `config.py`:
- ASR: 30 seconds (Whisper small on CPU can take up to 6s for a 7s clip)
- NMT: 10 seconds (Groq API is fast; local Helsinki is ~1s)
- TTS: 15 seconds (MMS-TTS can be slow on first synthesis)

Tracks health status and error counts per agent, displayed live in the Streamlit metrics panel.

---

### `agents/` — The 4 AI Agents

These do the actual AI work. Each agent has a primary model and a fallback.

#### `agents/__init__.py`
Exports all four agent classes.

#### `agents/asr_agent.py` — Agent 1 (ASR)
**Model:** `faster-whisper` with Whisper `small`, `device=cpu`, `compute_type=int8`

**What it does:** Transcribes English speech to text with word-level confidence scores and timestamps.

Key implementation details:
- Uses `faster-whisper` (CTranslate2 backend) instead of the original `openai-whisper` — approximately 4× faster on CPU for the same model size
- `compute_type=int8` reduces memory from ~960MB to ~460MB and increases CPU speed significantly
- `beam_size=3` (reduced from default 5) for faster decoding on CPU
- `vad_filter=True` — Whisper skips silent frames automatically, saving compute
- The generator from `model.transcribe()` is materialised into a list immediately — if you iterate it lazily and the pipeline continues, you lose the data
- Returns word-level `probability` scores which the Quality Gate uses for confidence checking

#### `agents/nmt_agent.py` — Agent 2 (Translation)
**Primary:** Groq API — `llama-3.1-8b-instant` (free tier, 14,400 requests/day)
**Fallback:** `Helsinki-NLP/opus-mt-en-hi` (offline, ~300MB, CPU)

**What it does:** Translates English text to Hindi with full MCP context injection.

The system prompt sent to the LLM contains three injected blocks from MCP servers:
1. Verified glossary from Bilingual Context Server (Server 4)
2. Locked terminology from Shared Context Server (Server 3)
3. Dialogue history from Shared Context Server (Server 3)

This means the translation is context-aware — it knows what was said before, uses consistent terminology, and benefits from verified translations for common phrases.

`temperature=0.2` keeps output deterministic and accurate rather than creative.

The `translate_fallback()` method is a separate public method (not a private `_method`) so the Resilience Proxy can call it cleanly without accessing private internals. This fixes a design flaw from the original code.

#### `agents/tts_agent.py` — Agent 3 (Speech Synthesis)
**Primary:** `facebook/mms-tts-hin` (HuggingFace Transformers, ~400MB, CPU)
**Fallback:** `gTTS` — Google Text-to-Speech via HTTP (free, no API key, requires internet)

**What it does:** Converts Hindi text to spoken audio as a float32 numpy array.

MMS-TTS-HIN is the correct model for your hardware. The original design used XTTS-v2 which requires a GPU and 8GB+ VRAM — completely unsuitable for your i5 with integrated graphics. MMS-TTS is Hindi-specific (not a generic multilingual model), runs in about 2 seconds on CPU, and uses only ~400MB of RAM.

The `VitsModel` output is a waveform tensor of shape `[1, 1, T]` or `[1, T]` — the `.squeeze().numpy()` call handles both shapes safely.

The `synthesize_fallback()` method calls gTTS which encodes MP3 via Google's servers, then decodes it to numpy via `pydub`. This requires internet but produces high-quality Hindi speech even if the local model fails.

#### `agents/evaluation_agent.py` — Agent 4 (Quality Scoring)
**Models:** None — uses `sacrebleu` and `jiwer` (pure Python, no neural network)

**What it does:** Scores each translation turn and logs results to `logs/eval_log.jsonl`.

Metrics computed:
- **BLEU** — translation quality against a reference if one is provided (optional)
- **WER** — word error rate for ASR if a ground-truth transcription is available (optional)
- **Latency** — total pipeline time in milliseconds
- **Quality flag** — categorical label (`ok`, `slow`, `very_slow`, `low_asr_confidence`, `empty_output`)

All metrics are written to a JSONL log file. You can open this file after a demo session to analyse results for your research paper.

---

### `pipeline/`

#### `pipeline/__init__.py`
Exports `RST_MAS_Orchestrator`.

#### `pipeline/orchestrator.py`
**The central coordinator.** This is the single class that the Streamlit app calls. It holds one instance of every agent and every MCP server, initialised once at startup.

The `translate_speech()` method runs the full 9-step pipeline described above. Every agent call is routed through `ResilienceProxyServer.call_with_timeout()` with explicit `args=()` and `kwargs={}` parameters — this fixes the positional-after-keyword Python error that was present in the original code.

The `_empty()` static method returns a consistent failure dict with the correct numpy array type and shape, preventing downstream crashes when something fails partway through.

---

### `utils/`

#### `utils/__init__.py`
Exports `record_audio` and `numpy_to_wav_bytes`.

#### `utils/audio_utils.py`

`record_audio()` — records from the default Windows microphone using `sounddevice`. Uses `blocking=True` for simplicity in a Streamlit context (no async complications). Raises a `RuntimeError` with a human-readable Windows-specific message if microphone access is denied or not found, instead of a raw PortAudio traceback.

`numpy_to_wav_bytes()` — converts a float32 numpy array to WAV-format bytes that Streamlit's `st.audio()` can play. Handles both mono and stereo inputs, clips values to prevent distortion, and writes a proper WAV header via `soundfile`.

---

## Models used and why

| Component | Model | RAM | Speed on i5 | Why chosen |
|-----------|-------|-----|-------------|------------|
| ASR | Whisper small (faster-whisper, int8, CPU) | ~460MB | 3–6s per 7s clip | Best balance of accuracy and speed on CPU. int8 quantisation is 4× faster than float32 |
| NMT primary | Groq API — Llama 3.1 8B Instant | 0MB local | ~0.5s (API) | Runs on Groq's GPU servers, zero local RAM. Free tier (14,400 req/day) is more than enough |
| NMT fallback | Helsinki-NLP/opus-mt-en-hi | ~300MB | ~1s | Offline, no API needed, reliable Hindi output |
| TTS primary | facebook/mms-tts-hin | ~400MB | ~2s | Hindi-specific VITS model, lightweight, CPU-friendly |
| TTS fallback | gTTS (Google TTS) | 0MB local | ~1s (API) | High-quality Hindi voice, no API key needed |
| Evaluation | sacrebleu + jiwer | ~20MB | Instant | Pure Python, no model needed |
| Noise suppression | noisereduce | ~30MB | ~0.2s | CPU-only spectral subtraction |

**Total peak RAM usage on your machine: ~5.3GB** (well within your 11.8GB)

---

## System requirements

| Component | Minimum | Your machine |
|-----------|---------|-------------|
| CPU | Any x64, 4+ cores | Intel i5-10210U ✅ |
| RAM | 8GB | 12GB ✅ |
| GPU | Not required | Intel UHD (integrated) ✅ |
| OS | Windows 10/11 64-bit | Windows 11 ✅ |
| Python | 3.10+ | Install 3.11 recommended |
| Internet | Required for Groq API and gTTS | ✅ |
| Microphone | Any built-in or USB mic | Built-in laptop mic ✅ |
| Storage | ~2GB for models | — |

---

## Setup and installation

### Step 1 — Install Python 3.11

Download from [python.org](https://www.python.org/downloads/). During installation, check **"Add Python to PATH"**.

Verify:
```bash
python --version
# Should show Python 3.11.x
```

### Step 2 — Create the project folder

```bash
mkdir rst_mas
cd rst_mas
```

Place all the code files into this folder following the structure shown in the [File structure](#file-structure-and-function-of-each-file) section.

### Step 3 — Create a virtual environment

```bash
python -m venv venv
venv\Scripts\activate or venv\Scripts\activate.bat
```

Your terminal prompt should now show `(venv)`.

### Step 4 — Install CPU-only PyTorch first

This is important. If you skip this step and install `torch` from requirements.txt directly, pip will download the CUDA version (~2.3GB) instead of the smaller CPU version (~750MB).

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### Step 5 — Install all other dependencies

```bash
pip install -r requirements.txt
```

This will take 3–5 minutes. All packages will be downloaded.

### Step 6 — Set up your API key

```bash
copy .env.example .env
```

Open `.env` in Notepad and replace `your_groq_api_key_here` with your actual key.

**How to get a free Groq API key:**
1. Go to [console.groq.com](https://console.groq.com)
2. Sign up with Google or GitHub (free)
3. Click "Create API Key"
4. Copy the key and paste it into `.env`

The free tier gives you 14,400 requests per day — far more than you will ever need for a college demo.

### Step 7 — Create the logs folder

```bash
mkdir logs
```

### Step 8 — Check microphone access on Windows

Go to **Windows Settings → Privacy & security → Microphone** and ensure microphone access is turned **On** for desktop apps.

---

## How to run

Every time you want to use the app:

```bash
# Make sure you are in the rst_mas folder
cd rst_mas

# Activate virtual environment (if not already active)
venv\Scripts\activate or venv\Scripts\activate.bat

# Run the app
streamlit run app.py
```

The browser will open automatically at `http://localhost:8501`.

**First run only:** The app will download model weights (~1.4GB total) into your HuggingFace cache folder. This happens automatically and only once. Subsequent runs will start in about 30–60 seconds.

---

## How to use the app

### Basic translation

1. Open the app in your browser (opens automatically)
2. In the **sidebar**, leave the default settings
3. Click **▶️ Start Recording**
4. Speak clearly in English into your microphone for up to 7 seconds
5. When recording stops, wait 5–10 seconds while the pipeline runs
6. The English transcription appears on the left, Hindi translation on the right
7. Hindi audio plays automatically — you will hear the translation

### Lock a terminology translation

If you want a specific English word to always translate to a specific Hindi word (useful for domain-specific terms):

1. In the sidebar under **Lock a term**, type the English word in the left box
2. Type the Hindi equivalent in the right box
3. Click **Lock term**
4. All future translations in this session will use your locked translation

Example: Lock "patient" → "रोगी" for a medical demo.

### Reading the metrics

- **Latency** — total time from recording end to audio output (target: under 10s on your machine)
- **ASR conf.** — Whisper's confidence in its transcription (0.0–1.0; below 0.6 triggers a retry)
- **NMT** — which translation provider was used (`GROQ` or `LOCAL`)
- **TTS** — which speech model was used (`mms` or `gtts`)
- Green checkboxes in the health panel = all agents running correctly

### Clearing the session

Click **🗑️ Clear context & history** in the sidebar to reset the dialogue memory and start a fresh session. The models stay loaded.

---

## Troubleshooting

**"Microphone not found or permission denied"**
Go to Windows Settings → Privacy & security → Microphone and enable access.

**"No speech detected"**
The energy threshold may be too high for a quiet microphone. Open `mcp_servers/audio_preprocessing.py` and lower the VAD threshold from `0.005` to `0.002` in the `is_speech()` method.

**Whisper is very slow (more than 15 seconds)**
Change `ASR_MODEL = "small"` to `ASR_MODEL = "base"` in `config.py`. The base model is faster (1–2s) with slightly lower accuracy.

**"Translation failed — check GROQ_API_KEY"**
Your `.env` file is missing the key or has a typo. Open `.env` and verify the key starts with `gsk_`. Alternatively set `NMT_PROVIDER = "local"` in `config.py` to use the offline Helsinki model.

**Hindi text shows as boxes or question marks**
Your browser or terminal is not rendering Devanagari script. This is a font issue in the terminal only — the Streamlit browser UI always renders Hindi correctly.

**gTTS fallback error**
gTTS requires internet. If you are on a restricted network, set `TTS_FALLBACK = "none"` in `config.py` and rely only on MMS-TTS.

**`ModuleNotFoundError` for any package**
Make sure your virtual environment is activated (`venv\Scripts\activate`) before running `streamlit run app.py`.

**App crashes on startup with memory error**
Close other applications to free RAM. The full model stack uses ~5.3GB. If RAM is still tight, switch to `ASR_MODEL = "tiny"` in `config.py` (~160MB).

---

## Research alignment

This system was built as part of a research project on **Real-Time Speech Translation using Multi-Agent Systems**. The architecture directly addresses gaps identified in a five-paper literature survey:

| Research gap identified | How RST-MAS addresses it |
|------------------------|--------------------------|
| No speech-to-speech MAS pipeline exists (Papers 1–4) | RST-MAS chains ASR + NMT + TTS agents end-to-end |
| MATE has ASR and TTS agents but no translation step between them (Paper 4) | NMT Agent is inserted between ASR and TTS with MCP context flow |
| All MAS communication is text-only (Paper 2) | Audio stream enters and exits the pipeline as numpy arrays via MCP preprocessing |
| ASR errors cascade through multi-agent chains (Papers 2, 3) | Quality Gate MCP Server intercepts low-confidence output before NMT |
| No cross-lingual shared context in MCP (Paper 5) | Bilingual Context Server is a novel MCP resource type with alignment fields |
| MCP has no audio stream server pattern (Paper 5) | Audio Preprocessing MCP Server introduces this pattern |
| No dialogue memory for contextual translation (Papers 1, 5) | Shared Context Server maintains rolling multi-turn history |

The evaluation log at `logs/eval_log.jsonl` records latency, ASR confidence, BLEU scores, and quality flags for every translation turn — providing the empirical data needed for the research outcomes described in Section h of the paper.

---

*Built for research purposes — RST-MAS College Project 2025*
