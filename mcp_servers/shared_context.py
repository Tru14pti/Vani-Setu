"""
MCP Server 3 — Shared Context Server
Maintains per-speaker and combined dialogue history.
Provides context injection for NMT agent.
Research alignment: Conversational MAS pipeline with
per-speaker memory — novel in speech translation domain.
"""
import time
from collections import deque
from typing import Optional, Dict, List
from config import MCP_CONTEXT_WINDOW_TURNS


class SharedContextServer:

    def __init__(self):
        # Separate history per speaker
        self._speaker_histories: Dict[str, deque] = {
            "A": deque(maxlen=MCP_CONTEXT_WINDOW_TURNS),
            "B": deque(maxlen=MCP_CONTEXT_WINDOW_TURNS)
        }
        # Combined chronological history (all speakers interleaved)
        self._combined_history: deque = deque(
            maxlen=MCP_CONTEXT_WINDOW_TURNS * 2
        )
        # Shared terminology locks (apply to all speakers)
        self._locked_terms: Dict[str, str] = {}
        # Per-speaker named entities
        self._entities: Dict[str, Dict[str, str]] = {"A": {}, "B": {}}
        # Session metadata
        self._meta: Dict = {}

    # ── Turn management ───────────────────────────────────────────────────────

    def push_turn(self,
                  speaker_id: str,
                  role: str,
                  text_source: str,
                  text_translated: Optional[str] = None,
                  source_lang: str = "en",
                  target_lang: str = "hi",
                  gender: str = "unknown"):
        """
        Store one completed translation turn.
        Stores source and translated text with language tags
        so history prompt can be built for either direction.
        """
        turn = {
            "speaker_id":      speaker_id,
            "role":            role,
            "source_text":     text_source,
            "translated_text": text_translated,
            "source_lang":     source_lang,
            "target_lang":     target_lang,
            "gender":          gender,
            "ts":              time.time()
        }
        if speaker_id in self._speaker_histories:
            self._speaker_histories[speaker_id].append(turn)
        self._combined_history.append(turn)

    # ── Context prompt builders ───────────────────────────────────────────────

    def get_history_prompt(self,
                           current_speaker_id: str = None) -> str:
        """
        Build NMT context prompt from combined history.
        Shows each turn with speaker label, source text,
        and translated text in the correct language tags.

        If current_speaker_id is provided, that speaker's turns
        are labelled 'I said' so the translator understands
        whose perspective the current translation is from.
        """
        if not self._combined_history:
            return ""

        lines = []
        for turn in self._combined_history:
            sid      = turn.get("speaker_id", "A")
            role     = turn.get("role", f"Speaker {sid}")
            src      = turn.get("source_text", "")
            tgt      = turn.get("translated_text", "")
            src_lang = turn.get("source_lang", "en").upper()
            tgt_lang = turn.get("target_lang", "hi").upper()

            # Label current speaker as "I" for NMT perspective
            label = "I" if sid == current_speaker_id else role

            line = f"{label} [{src_lang}]: {src}"
            if tgt:
                line += f" → [{tgt_lang}]: {tgt}"
            lines.append(line)

        return "Conversation history:\n" + "\n".join(lines)

    def get_speaker_history_prompt(self, speaker_id: str) -> str:
        """
        Return only a specific speaker's own history.
        Uses correct key names: source_text, translated_text.

        Bug fixed: was using old keys t['en'] and t['hi']
        which no longer exist in the turn dict.
        """
        history = self._speaker_histories.get(speaker_id, deque())
        if not history:
            return ""

        lines = []
        for t in history:
            src = t.get("source_text", "")
            tgt = t.get("translated_text", "")
            src_lang = t.get("source_lang", "en").upper()
            tgt_lang = t.get("target_lang", "hi").upper()
            line = f"[{src_lang}]: {src}"
            if tgt:
                line += f" → [{tgt_lang}]: {tgt}"
            lines.append(line)

        return "This speaker previously said:\n" + "\n".join(lines)

    def get_combined_history_display(self) -> List[dict]:
        """
        Return full history as a list for Streamlit UI display.
        Each dict has all keys: speaker_id, role, source_text,
        translated_text, source_lang, target_lang, gender, ts.
        """
        return list(self._combined_history)

    # ── Terminology locks ─────────────────────────────────────────────────────

    def lock_term(self, en_term: str, hi_term: str):
        """
        Lock a specific EN→HI translation for consistency.
        Applied to all speakers in the session.
        """
        self._locked_terms[en_term.lower().strip()] = hi_term.strip()

    def get_locked_terms(self) -> Dict[str, str]:
        return dict(self._locked_terms)

    def get_locked_terms_prompt(self) -> str:
        """
        Return locked terms formatted for NMT system prompt injection.
        Returns empty string if no terms locked.
        """
        if not self._locked_terms:
            return ""
        lines = [
            f"  {en} = {hi}"
            for en, hi in self._locked_terms.items()
        ]
        return "Always use these exact translations:\n" + "\n".join(lines)

    # ── Entity tracking per speaker ───────────────────────────────────────────

    def register_entity(self, speaker_id: str,
                        en_form: str, hi_form: str):
        """Register a named entity for a specific speaker."""
        if speaker_id in self._entities:
            self._entities[speaker_id][en_form.lower()] = hi_form

    def get_entities(self,
                     speaker_id: str = None) -> Dict[str, str]:
        """
        Get entities for a specific speaker or merged from all speakers.
        """
        if speaker_id:
            return dict(self._entities.get(speaker_id, {}))
        merged = {}
        for d in self._entities.values():
            merged.update(d)
        return merged

    # ── Session metadata ──────────────────────────────────────────────────────

    def set_meta(self, key: str, value):
        self._meta[key] = value

    def get_meta(self, key: str, default=None):
        return self._meta.get(key, default)

    def clear(self):
        """
        Reset entire session.
        Called from Streamlit sidebar clear button.
        Preserves class structure but empties all data.
        """
        for hist in self._speaker_histories.values():
            hist.clear()
        self._combined_history.clear()
        self._locked_terms.clear()
        for d in self._entities.values():
            d.clear()
        self._meta.clear()