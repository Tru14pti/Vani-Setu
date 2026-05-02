"""
Agent 3 — TTS Agent
Now supports both Hindi and English speech synthesis.
Hindi output:  facebook/mms-tts-hin  (for Speaker B to hear)
English output: gTTS English          (for Speaker A to hear)

MMS-TTS has English models but they are lower quality than gTTS.
gTTS is used for English output as primary — it is fast and clear.
"""
import io
import numpy as np
from config import TTS_MODEL, TTS_FALLBACK


class TTSAgent:

    def __init__(self):
        self._mms_hindi   = None
        self._mms_tok     = None
        self._torch       = None
        self._active_hi   = "none"
        self._init_hindi_tts()

    def _init_hindi_tts(self):
        """Load MMS-TTS-HIN for Hindi output."""
        try:
            from transformers import VitsModel, AutoTokenizer
            import torch
            print(f"[TTS] Loading {TTS_MODEL} (Hindi)...")
            self._mms_tok   = AutoTokenizer.from_pretrained(TTS_MODEL)
            self._mms_hindi = VitsModel.from_pretrained(TTS_MODEL)
            self._mms_hindi.eval()
            self._torch     = torch
            self._active_hi = "mms"
            print("[TTS] MMS-TTS-HIN ready.")
        except Exception as e:
            print(f"[TTS] MMS-TTS-HIN failed: {e} — will use gTTS for Hindi")
            self._active_hi = "gtts"

    def synthesize(self, text: str,
                   language: str = "hi",
                   tts_params: dict = None) -> dict:
        """
        Synthesise speech in the specified language.

        Args:
            text:       text to synthesise
            language:   "hi" → Hindi (Speaker B hears this)
                        "en" → English (Speaker A hears this)
            tts_params: from SpeakerProfileServer

        Returns dict:
            audio_np    (np.ndarray)
            sample_rate (int)
            success     (bool)
            provider    (str)
        """
        text = (text or "").strip()
        if not text:
            return self._empty()

        if language == "hi":
            return self._synth_hindi(text)
        else:
            return self._synth_english(text)

    def synthesize_fallback(self, text: str,
                            language: str = "hi", **_) -> dict:
        """Called by ResilienceProxyServer on timeout."""
        text = (text or "").strip()
        return self._synth_gtts(text, language)

    # ── Hindi synthesis ───────────────────────────────────────────────────────

    def _synth_hindi(self, text: str) -> dict:
        """Primary: MMS-TTS-HIN. Fallback: gTTS Hindi."""
        if self._active_hi == "mms" and self._mms_hindi:
            result = self._synth_mms(text)
            if result["success"]:
                return result
            print("[TTS] MMS failed at runtime — using gTTS Hindi")
        return self._synth_gtts(text, "hi")

    def _synth_mms(self, text: str) -> dict:
        try:
            inputs   = self._mms_tok(text, return_tensors="pt")
            with self._torch.no_grad():
                output = self._mms_hindi(**inputs)
            waveform = output.waveform.squeeze().numpy().astype(np.float32)
            peak     = np.max(np.abs(waveform))
            if peak > 1e-6:
                waveform = waveform / peak * 0.95
            return {
                "audio_np":    waveform,
                "sample_rate": self._mms_hindi.config.sampling_rate,
                "success":     True,
                "provider":    "mms-hin"
            }
        except Exception as e:
            print(f"[TTS] MMS synthesis error: {e}")
            return self._empty()

    # ── English synthesis ─────────────────────────────────────────────────────

    def _synth_english(self, text: str) -> dict:
        """
        English TTS using gTTS.
        Speaker A hears this when Speaker B has replied in Hindi.
        gTTS English is clear and natural — no local model needed.
        """
        return self._synth_gtts(text, "en")

    # ── gTTS (works for both en and hi) ──────────────────────────────────────

    def _synth_gtts(self, text: str, lang: str = "hi") -> dict:
        """
        Google TTS via HTTP. Free, no API key.
        lang: "hi" or "en"
        """
        try:
            from gtts import gTTS
            from pydub import AudioSegment

            tts     = gTTS(text=text, lang=lang, slow=False)
            mp3_buf = io.BytesIO()
            tts.write_to_fp(mp3_buf)
            mp3_buf.seek(0)

            seg     = AudioSegment.from_file(mp3_buf, format="mp3")
            seg     = seg.set_channels(1).set_frame_rate(22050)
            samples = np.array(seg.get_array_of_samples(),
                               dtype=np.float32) / 32768.0
            return {
                "audio_np":    samples,
                "sample_rate": 22050,
                "success":     True,
                "provider":    f"gtts-{lang}"
            }
        except Exception as e:
            print(f"[TTS] gTTS ({lang}) error: {e}")
            return self._empty()

    @staticmethod
    def _empty() -> dict:
        return {
            "audio_np":    np.zeros(100, dtype=np.float32),
            "sample_rate": 22050,
            "success":     False,
            "provider":    "none"
        }