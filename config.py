"""
RST-MAS Configuration
Tuned for: Intel i5-10210U · 12GB RAM · No dedicated GPU · Windows 11
Research alignment: Section k (Experimental Setup) of RST-MAS paper
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ── API Keys ──────────────────────────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# ── ASR — Whisper small via faster-whisper (CPU optimised) ───────────────────
# Research ref: ASR Agent — Whisper in pipeline/orchestrator.py
# Whisper "small" = ~1GB RAM, 3-6s on i5 CPU. DO NOT use large-v3 (needs GPU).
ASR_MODEL           = "small"       # options: "tiny", "base", "small"
ASR_DEVICE          = "cpu"         # i5-10210U has no CUDA GPU
ASR_COMPUTE_TYPE    = "int8"        # int8 is fastest on CPU (vs float16/float32)
ASR_LANGUAGE        = "en"
ASR_CONFIDENCE_THRESHOLD = 0.60     # lowered from 0.75 — Whisper small on CPU
                                    # gives slightly lower confidence scores

# ── NMT — Translation via Groq free tier ──────────────────────────────────────
# Research ref: NMT Translation Agent in orchestrator
# Groq runs Llama 3.1 8B on their servers — zero local RAM used
NMT_PROVIDER       = "groq"         # "groq" | "local"
NMT_MODEL_GROQ     = "llama-3.1-8b-instant"   # fastest Groq model, free tier
NMT_MODEL_LOCAL    = "Helsinki-NLP/opus-mt-en-hi"  # offline fallback
NMT_SOURCE_LANG    = "English"
NMT_TARGET_LANG    = "Hindi"
NMT_MAX_TOKENS     = 256            # translation output is always shorter than input

# ── TTS — facebook/mms-tts-hin (CPU friendly, ~400MB RAM) ────────────────────
# Research ref: TTS Agent in orchestrator
# XTTS-v2 was originally proposed but needs 8GB+ RAM and GPU — NOT suitable.
# MMS-TTS-HIN is Hindi-specific, lightweight, and runs on i5 CPU in ~2s.
TTS_MODEL          = "facebook/mms-tts-hin"
TTS_FALLBACK       = "gtts"         # gTTS via Google (free, no API key, needs net)
TTS_LANGUAGE       = "hi"

# ── Audio ─────────────────────────────────────────────────────────────────────
AUDIO_SAMPLE_RATE     = 16000       # Whisper requires 16kHz
AUDIO_MAX_DURATION    = 10          # max seconds to record per utterance
AUDIO_SILENCE_MS      = 500         # ms of silence to consider utterance done

# ── MCP Server Parameters ─────────────────────────────────────────────────────
# Research ref: 6 MCP servers described in paper Section k
MCP_QUALITY_RETRY_MAX    = 1        # only 1 retry on CPU to keep latency down
MCP_CONTEXT_WINDOW_TURNS = 8        # number of dialogue turns to keep in memory
MCP_LATENCY_BUDGET_MS    = 10000    # realistic budget for i5 CPU (10s not 300ms)
                                    # 300ms was GPU target; CPU target is ~5-10s

# ── Resilience Timeouts ───────────────────────────────────────────────────────
# Set generously for CPU — Whisper small can take 6s on i5
TIMEOUT_ASR_S  = 30.0
TIMEOUT_NMT_S  = 10.0
TIMEOUT_TTS_S  = 15.0

# ── Evaluation ────────────────────────────────────────────────────────────────
EVAL_ENABLED  = True
EVAL_LOG_PATH = "logs/eval_log.jsonl"

# ── Gender-aware translation ───────────────────────────────────────────────
# Hindi grammar changes based on speaker gender.
# "auto" = detect from audio pitch estimate
# "male" / "female" = force a specific gender
SPEAKER_A_GENDER = "auto"       # first speaker
SPEAKER_B_GENDER = "auto"       # second speaker
SPEAKER_A_NAME   = "Speaker A"
SPEAKER_B_NAME   = "Speaker B"

# ── Gap filling ────────────────────────────────────────────────────────────
# Instead of keeping [unclear] tokens, the gap filler agent tries to
# reconstruct the missing word using surrounding context.
GAP_FILL_ENABLED      = True
GAP_FILL_MIN_CONTEXT  = 3       # minimum words needed around gap to attempt fill
GAP_FILL_CONFIDENCE   = 0.55    # ASR confidence below this triggers gap fill
                                # (slightly higher than quality gate threshold)

# ── Conversational pipeline ────────────────────────────────────────────────
CONVERSATION_MODE     = True    # True = two speakers alternating
MAX_SPEAKERS          = 2

# ── Two-way translation language config ───────────────────────────────────────
# Speaker A speaks English, hears their own voice transcribed
# Speaker B speaks Hindi, hears English back
SPEAKER_A_SOURCE_LANG  = "en"          # what A speaks
SPEAKER_A_TARGET_LANG  = "hi"          # what B hears
SPEAKER_A_TTS_LANG     = "hi"          # TTS language for B's output

SPEAKER_B_SOURCE_LANG  = "hi"          # what B speaks
SPEAKER_B_TARGET_LANG  = "en"          # what A hears
SPEAKER_B_TTS_LANG     = "en"          # TTS language for A's output

# Whisper language codes per speaker
SPEAKER_A_ASR_LANG     = "en"          # Whisper transcribes English
SPEAKER_B_ASR_LANG     = "hi"          # Whisper transcribes Hindi

# NMT direction labels for prompt building
SPEAKER_A_NMT_SOURCE   = "English"
SPEAKER_A_NMT_TARGET   = "Hindi"
SPEAKER_B_NMT_SOURCE   = "Hindi"
SPEAKER_B_NMT_TARGET   = "English"

# English TTS model (for Speaker B output that Speaker A hears)
TTS_MODEL_EN = "tts_models/en/ljspeech/tacotron2-DDC"  # Coqui English
TTS_FALLBACK_EN = "gtts_en"

# ── Speaker routing table ──────────────────────────────────────────────────
# Single source of truth for per-speaker language direction.
# app.py and orchestrator.py both import from here.
SPEAKER_CONFIG = {
    "A": {
        "asr_lang":    SPEAKER_A_ASR_LANG,
        "source_lang": SPEAKER_A_SOURCE_LANG,
        "target_lang": SPEAKER_A_TARGET_LANG,
        "tts_lang":    SPEAKER_A_TTS_LANG,
        "nmt_source":  SPEAKER_A_NMT_SOURCE,
        "nmt_target":  SPEAKER_A_NMT_TARGET,
        "listener":    "B",
    },
    "B": {
        "asr_lang":    SPEAKER_B_ASR_LANG,
        "source_lang": SPEAKER_B_SOURCE_LANG,
        "target_lang": SPEAKER_B_TARGET_LANG,
        "tts_lang":    SPEAKER_B_TTS_LANG,
        "nmt_source":  SPEAKER_B_NMT_SOURCE,
        "nmt_target":  SPEAKER_B_NMT_TARGET,
        "listener":    "A",
    }
}