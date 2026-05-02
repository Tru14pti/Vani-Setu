"""
Agent 1 — ASR Agent
Now supports both English and Hindi transcription.
Speaker A → Whisper transcribes in English
Speaker B → Whisper transcribes in Hindi

Whisper supports Hindi natively — just pass language="hi"
"""
import numpy as np
from faster_whisper import WhisperModel
from config import ASR_MODEL, ASR_DEVICE, ASR_COMPUTE_TYPE


class ASRAgent:

    def __init__(self):
        print(f"[ASR] Loading Whisper '{ASR_MODEL}' on {ASR_DEVICE} ({ASR_COMPUTE_TYPE})...")
        self.model = WhisperModel(
            ASR_MODEL,
            device=ASR_DEVICE,
            compute_type=ASR_COMPUTE_TYPE
        )
        print("[ASR] Ready — supports English and Hindi transcription.")

    def transcribe(self, audio_np: np.ndarray,
                   sample_rate: int = 16000,
                   language: str = "en") -> dict:
        """
        Transcribe audio in the specified language.

        Args:
            audio_np:    float32 mono numpy array at 16kHz
            sample_rate: must be 16000
            language:    "en" for English (Speaker A)
                         "hi" for Hindi (Speaker B)

        Returns dict:
            text        (str)
            confidence  (float)
            segments    (list)
            language    (str)
        """
        if audio_np is None or len(audio_np) == 0:
            return {"text": "", "confidence": 0.0,
                    "segments": [], "language": language}

        segments_gen, info = self.model.transcribe(
            audio_np,
            language=language,       # key change — dynamic per speaker
            beam_size=3,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters={
                "min_silence_duration_ms": 300,
                "threshold": 0.5
            }
        )

        segments   = []
        all_probs  = []
        text_parts = []

        for seg in segments_gen:
            seg_words = []
            for word in (seg.words or []):
                seg_words.append({
                    "word":        word.word,
                    "start":       round(word.start, 2),
                    "end":         round(word.end, 2),
                    "probability": round(word.probability, 3)
                })
                all_probs.append(word.probability)
            segments.append({
                "text":  seg.text,
                "start": round(seg.start, 2),
                "end":   round(seg.end, 2),
                "words": seg_words
            })
            text_parts.append(seg.text.strip())

        avg_conf = round(float(np.mean(all_probs)), 3) if all_probs else 0.0

        return {
            "text":       " ".join(text_parts).strip(),
            "confidence": avg_conf,
            "segments":   segments,
            "language":   info.language
        }