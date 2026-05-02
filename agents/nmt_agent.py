"""
Agent 2 — NMT Translation Agent
Now supports both directions:
  English → Hindi  (Speaker A's turn)
  Hindi → English  (Speaker B's turn)

Groq Llama 3.1 handles both directions well.
Helsinki fallback uses opus-mt-hi-en for Hindi→English direction.
"""
from config import (
    NMT_MODEL_GROQ, NMT_MAX_TOKENS, GROQ_API_KEY,
    SPEAKER_A_NMT_SOURCE, SPEAKER_A_NMT_TARGET,
    SPEAKER_B_NMT_SOURCE, SPEAKER_B_NMT_TARGET
)

# Local fallback model names per direction
LOCAL_MODEL_EN_HI = "Helsinki-NLP/opus-mt-en-hi"
LOCAL_MODEL_HI_EN = "Helsinki-NLP/opus-mt-hi-en"


class NMTAgent:

    def __init__(self):
        self._groq_client       = None
        self._local_en_hi       = None   # MarianMTModel English→Hindi
        self._local_hi_en       = None   # MarianMTModel Hindi→English
        self._tok_en_hi         = None
        self._tok_hi_en         = None
        self._active_provider   = "none"
        self._init_providers()

    # ── Initialisation ────────────────────────────────────────────────────────

    def _init_providers(self):
        if GROQ_API_KEY and GROQ_API_KEY.strip() not in ("", "your_groq_api_key_here"):
            try:
                from groq import Groq
                self._groq_client   = Groq(api_key=GROQ_API_KEY.strip())
                self._active_provider = "groq"
                print(f"[NMT] Using Groq — {NMT_MODEL_GROQ} (both directions)")
                return
            except Exception as e:
                print(f"[NMT] Groq init failed: {e}")
        self._init_local_en_hi()
        self._init_local_hi_en()

    def _init_local_en_hi(self):
        try:
            from transformers import MarianMTModel, MarianTokenizer
            print(f"[NMT] Loading {LOCAL_MODEL_EN_HI}...")
            self._tok_en_hi   = MarianTokenizer.from_pretrained(LOCAL_MODEL_EN_HI)
            self._local_en_hi = MarianMTModel.from_pretrained(LOCAL_MODEL_EN_HI)
            self._local_en_hi.eval()
            self._active_provider = "local"
            print("[NMT] EN→HI local model ready.")
        except Exception as e:
            print(f"[NMT] EN→HI local model failed: {e}")

    def _init_local_hi_en(self):
        try:
            from transformers import MarianMTModel, MarianTokenizer
            print(f"[NMT] Loading {LOCAL_MODEL_HI_EN}...")
            self._tok_hi_en   = MarianTokenizer.from_pretrained(LOCAL_MODEL_HI_EN)
            self._local_hi_en = MarianMTModel.from_pretrained(LOCAL_MODEL_HI_EN)
            self._local_hi_en.eval()
            print("[NMT] HI→EN local model ready.")
        except Exception as e:
            print(f"[NMT] HI→EN local model failed: {e}")

    # ── Public interface ──────────────────────────────────────────────────────

    def translate(self,
                  text: str,
                  source_lang: str = "en",
                  target_lang: str = "hi",
                  context_prompt: str = "",
                  glossary_prompt: str = "",
                  locked_terms_prompt: str = "",
                  gender_instruction: str = "",
                  speaker_name: str = "Speaker") -> dict:
        """
        Translate text in either direction.

        Args:
            text:         source text
            source_lang:  "en" or "hi"
            target_lang:  "hi" or "en"
            ... (context args same as before)

        Returns dict with translated_text, provider, success.
        """
        text = (text or "").strip()
        if not text:
            return {"translated_text": "", "provider": "none",
                    "success": False, "direction": f"{source_lang}→{target_lang}"}

        clean = text.replace("[unclear]", "").strip()
        if not clean:
            return {"translated_text": "", "provider": "none",
                    "success": False, "direction": f"{source_lang}→{target_lang}"}

        direction = f"{source_lang}→{target_lang}"

        if self._groq_client:
            result = self._translate_groq(
                clean, source_lang, target_lang,
                context_prompt, glossary_prompt,
                locked_terms_prompt, gender_instruction,
                speaker_name
            )
            if result["success"]:
                return result
            print(f"[NMT] Groq failed ({direction}) — falling back to local")

        return self._translate_local(clean, source_lang, target_lang)

    def translate_fallback(self, text: str,
                           source_lang: str = "en",
                           target_lang: str = "hi", **_) -> dict:
        """Called by ResilienceProxyServer on timeout."""
        return self._translate_local(
            (text or "").strip(), source_lang, target_lang
        )

    @property
    def active_provider(self) -> str:
        return self._active_provider

    # ── Groq translation ──────────────────────────────────────────────────────

    def _translate_groq(self, text: str,
                        source_lang: str, target_lang: str,
                        context: str, glossary: str,
                        locked: str, gender: str,
                        speaker_name: str) -> dict:
        try:
            system = self._build_system_prompt(
                source_lang, target_lang,
                context, glossary, locked,
                gender, speaker_name
            )
            resp = self._groq_client.chat.completions.create(
                model=NMT_MODEL_GROQ,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": text}
                ],
                max_tokens=NMT_MAX_TOKENS,
                temperature=0.2
            )
            translated = resp.choices[0].message.content.strip()
            return {
                "translated_text": translated,
                "provider":        "groq",
                "success":         bool(translated),
                "direction":       f"{source_lang}→{target_lang}"
            }
        except Exception as e:
            print(f"[NMT] Groq error: {e}")
            return {"translated_text": "", "provider": "groq",
                    "success": False, "direction": f"{source_lang}→{target_lang}"}

    def _build_system_prompt(self, source_lang: str, target_lang: str,
                             context: str, glossary: str,
                             locked: str, gender: str,
                             speaker_name: str) -> str:
        """
        Build direction-aware system prompt.
        Hindi→English does not need gender instruction
        (English has no grammatical gender for verbs).
        """
        lang_names = {"en": "English", "hi": "Hindi"}
        src_name   = lang_names.get(source_lang, source_lang)
        tgt_name   = lang_names.get(target_lang, target_lang)
        script_note = " (Devanagari script only)" if target_lang == "hi" else ""

        parts = [
            f"You are an expert {src_name} to {tgt_name} translator.",
            f"You are translating speech from {speaker_name}.",
            f"Translate accurately and naturally into {tgt_name}{script_note}.",
            f"Output ONLY the {tgt_name} translation — no explanation, no other language.",
        ]

        # Gender instruction only matters for Hindi output
        if target_lang == "hi" and gender:
            parts.append(f"\n{gender}")

        if glossary:
            parts.append(f"\n{glossary}")
        if locked:
            parts.append(f"\n{locked}")
        if context:
            parts.append(f"\n{context}")

        return "\n".join(parts)

    # ── Local translation ─────────────────────────────────────────────────────

    def _translate_local(self, text: str,
                         source_lang: str,
                         target_lang: str) -> dict:
        """
        Route to correct local MarianMT model based on direction.
        """
        direction = f"{source_lang}→{target_lang}"

        if source_lang == "en" and target_lang == "hi":
            model = self._local_en_hi
            tok   = self._tok_en_hi
            if not model:
                self._init_local_en_hi()
                model, tok = self._local_en_hi, self._tok_en_hi

        elif source_lang == "hi" and target_lang == "en":
            model = self._local_hi_en
            tok   = self._tok_hi_en
            if not model:
                self._init_local_hi_en()
                model, tok = self._local_hi_en, self._tok_hi_en
        else:
            return {"translated_text": text, "provider": "passthrough",
                    "success": True, "direction": direction}

        if not model or not tok:
            return {"translated_text": "", "provider": "local",
                    "success": False, "direction": direction}

        try:
            import torch
            inputs = tok(
                [text],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512
            )
            with torch.no_grad():
                tokens = model.generate(
                    **inputs,
                    num_beams=4,
                    max_length=512,
                    early_stopping=True
                )
            translated = tok.decode(
                tokens[0], skip_special_tokens=True
            ).strip()
            return {
                "translated_text": translated,
                "provider":        "local",
                "success":         bool(translated),
                "direction":       direction
            }
        except Exception as e:
            print(f"[NMT] Local error ({direction}): {e}")
            return {"translated_text": "", "provider": "local",
                    "success": False, "direction": direction}