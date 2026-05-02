"""
Agent 4 — Evaluation Agent
Research alignment: Obj 3 & 4 of RST-MAS — BLEU, WER, latency scoring.
Runs entirely on CPU using sacrebleu and jiwer — no ML model needed.
Logs to JSONL for later analysis (aligned to research outcome Section h).
"""
import time
import json
import os
from config import EVAL_ENABLED, EVAL_LOG_PATH


class EvaluationAgent:

    def __init__(self):
        log_dir = os.path.dirname(EVAL_LOG_PATH)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

    def evaluate(self,
                 source_en: str,
                 translated_hi: str,
                 latency_ms: float = 0.0,
                 asr_confidence: float = 0.0,
                 provider: str = "unknown",
                 reference_hi: str = None,
                 asr_reference: str = None,
                 asr_hypothesis: str = None) -> dict:
        """
        Compute quality metrics for one translation turn.

        Args:
            source_en:       original English text
            translated_hi:   output Hindi text
            latency_ms:      total pipeline time
            asr_confidence:  Whisper confidence score
            provider:        which NMT provider was used
            reference_hi:    gold Hindi (optional — for BLEU)
            asr_reference:   gold English (optional — for WER)
            asr_hypothesis:  ASR output English (optional — for WER)

        Returns metrics dict. Also written to EVAL_LOG_PATH if enabled.
        """
        metrics = {
            "timestamp":      round(time.time(), 2),
            "source_en":      source_en,
            "translated_hi":  translated_hi,
            "latency_ms":     round(latency_ms, 1),
            "asr_confidence": round(asr_confidence, 3),
            "provider":       provider,
            "bleu":           None,
            "wer":            None,
            "quality_flag":   "ok"
        }

        # BLEU — only if reference translation provided
        if reference_hi and translated_hi:
            try:
                import sacrebleu
                score = sacrebleu.sentence_bleu(
                    translated_hi, [reference_hi]
                )
                metrics["bleu"] = round(score.score, 2)
            except Exception:
                pass

        # WER — only if ASR reference provided
        if asr_reference and asr_hypothesis:
            try:
                from jiwer import wer
                metrics["wer"] = round(
                    wer(asr_reference, asr_hypothesis), 4
                )
            except Exception:
                pass

        # Quality flags
        if not translated_hi.strip():
            metrics["quality_flag"] = "empty_output"
        elif latency_ms > 15000:
            metrics["quality_flag"] = "very_slow"
        elif latency_ms > 8000:
            metrics["quality_flag"] = "slow"
        elif asr_confidence < 0.5:
            metrics["quality_flag"] = "low_asr_confidence"

        if EVAL_ENABLED:
            self._log(metrics)

        return metrics

    def _log(self, metrics: dict):
        try:
            with open(EVAL_LOG_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(metrics, ensure_ascii=False) + "\n")
        except Exception as e:
            print(f"[Eval] Log write failed: {e}")