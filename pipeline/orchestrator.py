"""
RST-MAS Pipeline Orchestrator
Bidirectional two-speaker conversational translation:
  Speaker A → speaks English → translated to Hindi → Speaker B hears
  Speaker B → speaks Hindi   → translated to English → Speaker A hears
"""
import warnings
import logging
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
logging.getLogger("transformers").setLevel(logging.ERROR)

import time
import numpy as np

from mcp_servers import (
    AudioPreprocessingServer,
    QualityGateServer,
    SharedContextServer,
    BilingualContextServer,
    SpeakerProfileServer,
    ResilienceProxyServer,
)
from agents import ASRAgent, NMTAgent, TTSAgent, EvaluationAgent
from agents.gap_filler_agent import GapFillerAgent
from config import SPEAKER_CONFIG


class RST_MAS_Orchestrator:

    def __init__(self):
        print("=" * 55)
        print("[Orchestrator] RST-MAS — bidirectional two-speaker mode")

        # ── MCP Servers ───────────────────────────────────────────────────────
        self.audio_pre    = AudioPreprocessingServer()
        self.quality_gate = QualityGateServer()
        self.shared_ctx   = SharedContextServer()
        self.bilingual    = BilingualContextServer()
        self.speaker_prof = SpeakerProfileServer()
        self.resilience   = ResilienceProxyServer()
        print("[MCP] All 6 servers ready.")

        # ── Agents ────────────────────────────────────────────────────────────
        self.asr        = ASRAgent()
        self.nmt        = NMTAgent()
        self.tts        = TTSAgent()
        self.evaluator  = EvaluationAgent()
        self.gap_filler = GapFillerAgent()
        print("[Agents] All 5 agents ready (including GapFiller).")
        print("[Orchestrator] Ready — EN↔HI bidirectional pipeline active.")

    # ─────────────────────────────────────────────────────────────────────────
    def translate_speech(self,
                         audio_np: np.ndarray,
                         sample_rate: int = 16000,
                         utterance_id: str = "0",
                         speaker_id: str = "A") -> dict:
        """
        Translate one speaker turn end-to-end.

        Speaker A:  English audio → Hindi text + Hindi audio (B hears)
        Speaker B:  Hindi audio   → English text + English audio (A hears)

        All language routing comes from SPEAKER_CONFIG — no hardcoding.
        """
        t_start = time.time()

        # ── Language routing — everything flows from SPEAKER_CONFIG ───────────
        cfg         = SPEAKER_CONFIG[speaker_id]
        asr_lang    = cfg["asr_lang"]       # "en" for A, "hi" for B
        source_lang = cfg["source_lang"]    # "en" for A, "hi" for B
        target_lang = cfg["target_lang"]    # "hi" for A, "en" for B
        tts_lang    = cfg["tts_lang"]       # "hi" for A, "en" for B
        listener_id = cfg["listener"]       # "B" for A, "A" for B

        # ── Speaker and listener profiles ─────────────────────────────────────
        self.speaker_prof.set_active_speaker(speaker_id)
        speaker_profile  = self.speaker_prof.get_profile(speaker_id)
        listener_profile = self.speaker_prof.get_profile(listener_id)

        # ── STEP 1: MCP Server 1 — Audio Preprocessing ───────────────────────
        pre = self.audio_pre.process(audio_np)
        if not pre["has_speech"]:
            return self._empty("no_speech", speaker_id, cfg)

        clean_audio = pre["audio"]

        # Update speaker profile with gender detection from this audio
        self.speaker_prof.update_from_audio(clean_audio, sample_rate,
                                            speaker_id)
        # Refresh profile after update so gender is current
        speaker_profile = self.speaker_prof.get_profile(speaker_id)

        # ── STEP 2: Agent 1 — ASR ─────────────────────────────────────────────
        # asr_lang tells Whisper which language to transcribe
        # Speaker A → "en", Speaker B → "hi"
        asr_result = self.resilience.call_with_timeout(
            agent_name="asr",
            primary_fn=self.asr.transcribe,
            fallback_fn=None,
            args=(clean_audio, sample_rate, asr_lang),
            kwargs={}
        )
        if not asr_result or not asr_result.get("text"):
            return self._empty("asr_failed", speaker_id, cfg)

        # ── STEP 3: MCP Server 2 — Quality Gate ──────────────────────────────
        gate = self.quality_gate.check(asr_result, utterance_id)

        if gate["should_retry"]:
            # One retry — pass asr_lang so retry is in the right language
            asr_result = self.asr.transcribe(clean_audio, sample_rate,
                                             asr_lang)
            gate       = self.quality_gate.check(asr_result, utterance_id)

        if not gate["passed"] and not gate["cleaned_text"]:
            return self._empty("quality_gate_failed", speaker_id, cfg)

        raw_text    = gate["cleaned_text"] or asr_result["text"]
        asr_conf    = asr_result.get("confidence", 0.0)
        has_unclear = gate.get("has_unclear", False)

        # ── STEP 4: Agent 5 — Gap Filler ─────────────────────────────────────
        # Fills [unclear] tokens using conversation context
        # before the text reaches the translator
        gap_fill_result = {
            "gaps_found":   0,
            "gaps_filled":  0,
            "used_fallback": True
        }

        if has_unclear:
            gap_fill_result = self.gap_filler.fill_gaps(
                text=raw_text,
                dialogue_history=self.shared_ctx.get_history_prompt(
                    speaker_id),
                domain_vocab=self.bilingual.build_glossary_prompt(
                    max_terms=10),
                speaker_name=speaker_profile.name
            )
            source_text = gap_fill_result["filled_text"]
        else:
            source_text = raw_text

        if not source_text.strip():
            return self._empty("empty_transcript", speaker_id, cfg)

        # ── STEP 5: MCP Servers 3 + 4 — Read context for NMT ─────────────────
        context_prompt      = self.shared_ctx.get_history_prompt(speaker_id)
        glossary_prompt     = self.bilingual.build_glossary_prompt()
        locked_terms_prompt = self.shared_ctx.get_locked_terms_prompt()

        # Gender instruction only injected when translating INTO Hindi
        # English grammar has no grammatical gender for verbs
        gender_instruction = ""
        if target_lang == "hi":
            gender_instruction = self.speaker_prof.get_gender_instruction(
                speaker_id)

        # ── STEP 6: Agent 2 — NMT Translation ────────────────────────────────
        # source_lang and target_lang control the translation direction
        # Speaker A: "en" → "hi"
        # Speaker B: "hi" → "en"
        nmt_result = self.resilience.call_with_timeout(
            agent_name="nmt",
            primary_fn=self.nmt.translate,
            fallback_fn=self.nmt.translate_fallback,
            args=(source_text,),
            kwargs={
                "source_lang":         source_lang,
                "target_lang":         target_lang,
                "context_prompt":      context_prompt,
                "glossary_prompt":     glossary_prompt,
                "locked_terms_prompt": locked_terms_prompt,
                "gender_instruction":  gender_instruction,
                "speaker_name":        speaker_profile.name
            }
        )
        if not nmt_result or not nmt_result.get("success"):
            return self._empty("nmt_failed", speaker_id, cfg)

        translated_text = nmt_result["translated_text"]

        # ── STEP 7: MCP Server 3 — Write turn to shared context ───────────────
        self.shared_ctx.push_turn(
            speaker_id=speaker_id,
            role=speaker_profile.name,
            text_source=source_text,
            text_translated=translated_text,
            source_lang=source_lang,
            target_lang=target_lang,
            gender=speaker_profile.gender
        )

        # ── STEP 8: Agent 3 — TTS ─────────────────────────────────────────────
        # tts_lang controls which language is synthesised
        # Speaker A turn → "hi" (B hears Hindi)
        # Speaker B turn → "en" (A hears English)
        tts_params = self.speaker_prof.get_tts_params(speaker_id)
        tts_result = self.resilience.call_with_timeout(
            agent_name="tts",
            primary_fn=self.tts.synthesize,
            fallback_fn=self.tts.synthesize_fallback,
            args=(translated_text,),
            kwargs={
                "language":   tts_lang,
                "tts_params": tts_params
            }
        )
        if not tts_result or not tts_result.get("success"):
            return self._empty("tts_failed", speaker_id, cfg)

        # ── STEP 9: Agent 4 — Evaluation ─────────────────────────────────────
        latency_ms = (time.time() - t_start) * 1000
        metrics    = self.evaluator.evaluate(
            source_en=source_text,
            translated_hi=translated_text,
            latency_ms=latency_ms,
            asr_confidence=asr_conf,
            provider=nmt_result.get("provider", "unknown")
        )

        return {
            # Audio — what the listener hears
            "output_audio_np":    tts_result["audio_np"],
            "output_sample_rate": tts_result["sample_rate"],
            # Text
            "source_text":        source_text,
            "translated_text":    translated_text,
            "raw_asr_text":       raw_text,
            # Language direction
            "source_lang":        source_lang,
            "target_lang":        target_lang,
            "direction":          nmt_result.get(
                                    "direction",
                                    f"{source_lang}→{target_lang}"),
            # Speaker / listener info
            "speaker_id":         speaker_id,
            "speaker_name":       speaker_profile.name,
            "listener_id":        listener_id,
            "listener_name":      listener_profile.name,
            "speaker_gender":     speaker_profile.gender,
            "gender_confidence":  speaker_profile.gender_confidence,
            # Pipeline metadata
            "metrics":            metrics,
            "status":             "ok",
            "provider":           nmt_result.get("provider", "unknown"),
            "tts_provider":       tts_result.get("provider", "unknown"),
            "gate_reason":        gate["reason"],
            "gap_fill":           gap_fill_result
        }

    # ─────────────────────────────────────────────────────────────────────────
    @staticmethod
    def _empty(status: str,
               speaker_id: str = "A",
               cfg: dict = None) -> dict:
        """
        Consistent failure return dict.
        Every key that app.py reads must exist here
        to prevent KeyError on any failure path.
        """
        if cfg is None:
            cfg = SPEAKER_CONFIG.get(speaker_id, SPEAKER_CONFIG["A"])
        listener_id = cfg.get("listener", "B")
        return {
            "output_audio_np":    np.zeros(100, dtype=np.float32),
            "output_sample_rate": 22050,
            "source_text":        "",
            "translated_text":    "",
            "raw_asr_text":       "",
            "source_lang":        cfg.get("source_lang", "en"),
            "target_lang":        cfg.get("target_lang", "hi"),
            "direction":          "",
            "speaker_id":         speaker_id,
            "speaker_name":       f"Speaker {speaker_id}",
            "listener_id":        listener_id,
            "listener_name":      f"Speaker {listener_id}",
            "speaker_gender":     "unknown",
            "gender_confidence":  0.0,
            "metrics":            {},
            "status":             status,
            "provider":           "none",
            "tts_provider":       "none",
            "gate_reason":        "",
            "gap_fill":           {
                "gaps_found":    0,
                "gaps_filled":   0,
                "used_fallback": True
            }
        }