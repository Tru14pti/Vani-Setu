"""
MCP Server 2 — Quality Gate Server (updated)
Now separates two concerns:
  1. Should we RETRY ASR? (confidence below threshold)
  2. Are there [unclear] tokens? (passed to GapFillerAgent, not masked here)

The gate no longer masks words as [unclear] in the final output.
Instead it flags them for the GapFillerAgent to handle contextually.
This is the key change that enables context-aware gap filling.
"""
from config import ASR_CONFIDENCE_THRESHOLD, MCP_QUALITY_RETRY_MAX


class QualityGateServer:

    def __init__(self):
        self._retry_counts: dict = {}

    def check(self, asr_result: dict, utterance_id: str = "0") -> dict:
        """
        Evaluate ASR output quality.

        Returns dict:
            passed          (bool)
            should_retry    (bool)
            reason          (str)
            cleaned_text    (str)  — text with word-level [unclear] markers
                                     preserved for GapFillerAgent
            has_unclear     (bool) — True if any [unclear] tokens present
            avg_confidence  (float)
        """
        text        = (asr_result.get("text") or "").strip()
        confidence  = float(asr_result.get("confidence") or 0.0)
        segments    = asr_result.get("segments") or []

        if not text:
            return self._result(False, False, "Empty transcription",
                                "", False, 0.0)

        if len(text.split()) < 2:
            return self._result(True, False, "Short — passed",
                                text, False, confidence)

        # Retry decision
        if confidence < ASR_CONFIDENCE_THRESHOLD:
            retries = self._retry_counts.get(utterance_id, 0)
            if retries < MCP_QUALITY_RETRY_MAX:
                self._retry_counts[utterance_id] = retries + 1
                return self._result(
                    False, True,
                    f"Low confidence {confidence:.2f} — retry {retries+1}",
                    text, False, confidence
                )
            self._retry_counts.pop(utterance_id, None)

        # Mark individual low-confidence words as [unclear]
        # These are passed to GapFillerAgent — NOT dropped here
        marked_text = self._mark_low_confidence_words(segments, text)
        has_unclear = "[unclear]" in marked_text

        self._retry_counts.pop(utterance_id, None)
        return self._result(
            True, False,
            f"Passed — conf: {confidence:.2f}" +
            (" — gaps sent to filler" if has_unclear else ""),
            marked_text, has_unclear, confidence
        )

    def _mark_low_confidence_words(self, segments: list,
                                    fallback: str) -> str:
        """
        Mark words with probability < 0.4 as [unclear].
        These are handed to GapFillerAgent for contextual reconstruction.
        """
        if not segments:
            return fallback
        words = []
        for seg in segments:
            for word_info in seg.get("words") or []:
                w    = (word_info.get("word") or "").strip()
                prob = float(word_info.get("probability") or 1.0)
                if w:
                    words.append(w if prob >= 0.4 else "[unclear]")
        result = " ".join(words).strip()
        return result if result else fallback

    @staticmethod
    def _result(passed, should_retry, reason,
                cleaned_text, has_unclear, avg_conf) -> dict:
        return {
            "passed":         passed,
            "should_retry":   should_retry,
            "reason":         reason,
            "cleaned_text":   cleaned_text,
            "has_unclear":    has_unclear,
            "avg_confidence": avg_conf
        }