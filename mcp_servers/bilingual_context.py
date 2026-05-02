"""
MCP Server 4 — Bilingual Context Server
Research alignment: Novel MCP resource type proposed in RST-MAS paper (Section i).
Extends MCP's resource schema with source_lang, target_lang, alignment_confidence.
Provides EN→HI glossary injection into NMT prompts for consistent terminology.
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class BilingualEntry:
    """
    Novel MCP resource type — BilingualEntry.
    Fields source_lang, target_lang, alignment_confidence are the proposed
    extension to MCP's standard resource schema (gap identified in P5).
    """
    source_lang:          str   = "en"
    target_lang:          str   = "hi"
    source_text:          str   = ""
    target_text:          str   = ""
    alignment_confidence: float = 1.0
    domain:               Optional[str] = None


class BilingualContextServer:
    """
    MCP Server 4 — exposes bilingual alignment resources to all agents.
    Pre-loaded with a verified EN→HI glossary covering common conversational
    and domain-specific terms. Agents query this before translation.
    """

    # Verified EN→HI glossary — high-quality baseline for demo
    BUILTIN_GLOSSARY: dict[str, str] = {
        # Greetings
        "hello":           "नमस्ते",
        "hi":              "नमस्ते",
        "good morning":    "सुप्रभात",
        "good evening":    "शुभ संध्या",
        "good night":      "शुभ रात्रि",
        "goodbye":         "अलविदा",
        # Common phrases
        "thank you":       "धन्यवाद",
        "please":          "कृपया",
        "yes":             "हाँ",
        "no":              "नहीं",
        "sorry":           "माफ़ कीजिए",
        "excuse me":       "माफ़ कीजिए",
        "how are you":     "आप कैसे हैं",
        "i am fine":       "मैं ठीक हूँ",
        "my name is":      "मेरा नाम है",
        "what is your name": "आपका नाम क्या है",
        # Locations / navigation
        "where is":        "कहाँ है",
        "hospital":        "अस्पताल",
        "doctor":          "डॉक्टर",
        "police":          "पुलिस",
        "railway station": "रेलवे स्टेशन",
        "airport":         "हवाई अड्डा",
        "hotel":           "होटल",
        "market":          "बाज़ार",
        # Basic needs
        "water":           "पानी",
        "food":            "खाना",
        "help":            "मदद",
        "i need help":     "मुझे मदद चाहिए",
        "how much":        "कितना",
        "money":           "पैसे",
        "time":            "समय",
        # Numbers
        "one":   "एक", "two": "दो", "three": "तीन",
        "four":  "चार", "five": "पाँच",
    }

    def __init__(self):
        self._entries: list[BilingualEntry] = []
        for en, hi in self.BUILTIN_GLOSSARY.items():
            self._entries.append(BilingualEntry(
                source_text=en.lower(),
                target_text=hi,
                alignment_confidence=1.0,
                domain="general"
            ))

    def add_entry(self, source: str, target: str,
                  confidence: float = 1.0,
                  domain: Optional[str] = None):
        """Add a new bilingual entry (called from Streamlit UI term-lock)."""
        self._entries.append(BilingualEntry(
            source_text=source.lower().strip(),
            target_text=target.strip(),
            alignment_confidence=confidence,
            domain=domain
        ))

    def build_glossary_prompt(self, max_terms: int = 20) -> str:
        """
        Build a compact glossary block injected into NMT system prompt.
        Only includes high-confidence terms to avoid polluting the prompt.
        """
        high_conf = [e for e in self._entries
                     if e.alignment_confidence >= 0.9][:max_terms]
        if not high_conf:
            return ""
        lines = [f"  {e.source_text} → {e.target_text}"
                 for e in high_conf]
        return ("Use these verified EN→HI translations:\n"
                + "\n".join(lines))

    def lookup(self, text: str) -> Optional[str]:
        """Quick exact-match lookup for a source phrase."""
        text_l = text.lower().strip()
        for e in self._entries:
            if e.source_text == text_l and e.alignment_confidence >= 0.9:
                return e.target_text
        return None

    def get_all_entries(self) -> list[BilingualEntry]:
        return list(self._entries)