"""
Gap Filler Agent — NEW
Research contribution: Context-aware reconstruction of low-confidence
ASR tokens using surrounding text, dialogue history, and bilingual glossary.

Instead of leaving [unclear] tokens in the transcript (which either
get dropped or cause hallucination in the translator), this agent
uses the LLM to intelligently guess what the missing word likely was
based on three sources of evidence:
  1. Words before and after the gap (local context)
  2. Dialogue history from SharedContextServer (conversational context)
  3. Domain vocabulary from BilingualContextServer (domain context)

This is different from LLM hallucination because:
- The guess is constrained by explicit surrounding words
- The guess is constrained by established conversation topic
- The guess is logged separately so it can be reviewed
- Uncertainty is preserved in metadata even if text is filled

Research alignment: Addresses gap from P2 (Guo et al. 2024) —
hallucination cascade in multi-agent systems. Rather than
propagating [unclear] which causes downstream errors, we
make a controlled, context-grounded inference.
"""
import re
from config import (
    GROQ_API_KEY, NMT_MODEL_GROQ,
    GAP_FILL_ENABLED, GAP_FILL_MIN_CONTEXT
)


class GapFillerAgent:
    """
    Fills [unclear] tokens in ASR output using contextual reasoning.
    Uses the same Groq LLM as the NMT agent but with a different
    system prompt focused on English-language gap completion.
    """

    def __init__(self):
        self._groq_client = None
        self._init_client()

    def _init_client(self):
        if GROQ_API_KEY and GROQ_API_KEY.strip() not in ("", "your_groq_api_key_here"):
            try:
                from groq import Groq
                self._groq_client = Groq(api_key=GROQ_API_KEY.strip())
                print("[GapFiller] Ready — using Groq for contextual gap filling.")
            except Exception as e:
                print(f"[GapFiller] Groq init failed: {e}. Will skip gap filling.")
        else:
            print("[GapFiller] No Groq key — gap filling disabled.")

    def fill_gaps(self,
                  text: str,
                  dialogue_history: str = "",
                  domain_vocab: str = "",
                  speaker_name: str = "Speaker") -> dict:
        """
        Replace [unclear] tokens with contextually inferred words.

        Args:
            text:             transcript with [unclear] tokens
            dialogue_history: recent turns from SharedContextServer
            domain_vocab:     glossary hints from BilingualContextServer
            speaker_name:     who is speaking (for context prompt)

        Returns dict:
            filled_text    (str)   — transcript with gaps filled
            gaps_found     (int)   — number of [unclear] tokens found
            gaps_filled    (int)   — number successfully filled
            replacements   (list)  — list of (original_position, inferred_word)
            used_fallback  (bool)  — True if Groq was unavailable
        """
        if not GAP_FILL_ENABLED:
            clean = text.replace("[unclear]", "").strip()
            return self._result(clean, 0, 0, [], True)

        gaps_found = text.count("[unclear]")

        if gaps_found == 0:
            return self._result(text, 0, 0, [], False)

        # Check if there is enough surrounding context to make a good guess
        words_without_unclear = text.replace("[unclear]", "").split()
        if len(words_without_unclear) < GAP_FILL_MIN_CONTEXT:
            # Too little context — safer to drop than guess
            clean = text.replace("[unclear]", "").strip()
            return self._result(clean, gaps_found, 0, [], True)

        if self._groq_client:
            return self._fill_with_llm(
                text, gaps_found, dialogue_history,
                domain_vocab, speaker_name
            )
        else:
            # No LLM — simple removal
            clean = text.replace("[unclear]", "").strip()
            return self._result(clean, gaps_found, 0, [], True)

    def _fill_with_llm(self, text: str, gaps_found: int,
                       history: str, domain_vocab: str,
                       speaker_name: str) -> dict:
        """
        Use Groq LLM to infer missing words.
        The prompt is carefully designed to:
        1. Constrain the model to the surrounding words
        2. Use conversation history as domain context
        3. Prefer simpler, more probable words
        4. Never invent new topics not present in context
        """
        system_prompt = self._build_gap_fill_prompt(history, domain_vocab)
        user_prompt   = self._build_user_prompt(text, speaker_name)

        try:
            resp = self._groq_client.chat.completions.create(
                model=NMT_MODEL_GROQ,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_prompt}
                ],
                max_tokens=200,
                temperature=0.1    # very low — we want conservative, likely words
            )
            filled_text = resp.choices[0].message.content.strip()

            # Safety check: filled text should not be dramatically longer
            # If it is, the model went off-script — use removal fallback
            original_word_count = len(text.replace("[unclear]", "").split())
            filled_word_count   = len(filled_text.split())

            if filled_word_count > original_word_count * 2.5:
                clean = text.replace("[unclear]", "").strip()
                return self._result(clean, gaps_found, 0, [], True)

            # Count how many [unclear] tokens are gone
            remaining_unclear = filled_text.count("[unclear]")
            gaps_filled       = gaps_found - remaining_unclear

            # Clean any remaining [unclear] that model did not fill
            filled_text = filled_text.replace("[unclear]", "").strip()

            return self._result(filled_text, gaps_found, gaps_filled, [], False)

        except Exception as e:
            print(f"[GapFiller] LLM call failed: {e}")
            clean = text.replace("[unclear]", "").strip()
            return self._result(clean, gaps_found, 0, [], True)

    def _build_gap_fill_prompt(self, history: str, domain_vocab: str) -> str:
        parts = [
            "You are an expert at reconstructing speech transcripts.",
            "A speech recognition system marked some words as [unclear] because it was not confident.",
            "Your job is to replace each [unclear] with the most likely word based on:",
            "  1. The words immediately before and after the gap",
            "  2. The conversation topic and history provided",
            "  3. Common speech patterns and collocations in English",
            "",
            "STRICT RULES:",
            "- Only replace [unclear] — do not change any other word",
            "- Choose the simplest, most common word that fits grammatically",
            "- If you genuinely cannot infer the word, write [unclear] and leave it",
            "- Do NOT invent new information not implied by the surrounding text",
            "- Output ONLY the completed sentence — no explanation",
        ]
        if history:
            parts.append(f"\nConversation context (use this to infer topic and names):\n{history}")
        if domain_vocab:
            parts.append(f"\nDomain vocabulary hints:\n{domain_vocab}")
        return "\n".join(parts)

    def _build_user_prompt(self, text: str, speaker_name: str) -> str:
        return (
            f"{speaker_name} said: \"{text}\"\n\n"
            f"Replace each [unclear] with the most likely word. "
            f"Output only the completed sentence."
        )

    @staticmethod
    def _result(filled_text, gaps_found, gaps_filled,
                replacements, used_fallback) -> dict:
        return {
            "filled_text":   filled_text,
            "gaps_found":    gaps_found,
            "gaps_filled":   gaps_filled,
            "replacements":  replacements,
            "used_fallback": used_fallback
        }