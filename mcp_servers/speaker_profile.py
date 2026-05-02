"""
MCP Server 5 — Speaker Profile Server (updated)
Now handles TWO speakers with independent profiles.
Detects and stores gender for each speaker separately.
Gender is used by NMT agent to produce grammatically
correct gendered Hindi verb forms and adjectives.

Research contribution: First MCP server to maintain
per-speaker gender profiles for grammatically correct
Hindi translation in a conversational MAS pipeline.
"""
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Dict
from config import (
    AUDIO_SAMPLE_RATE,
    SPEAKER_A_GENDER, SPEAKER_B_GENDER,
    SPEAKER_A_NAME, SPEAKER_B_NAME
)


@dataclass
class SpeakerProfile:
    speaker_id:      str   = "A"
    name:            str   = "Speaker A"
    gender:          str   = "unknown"    # "male" | "female" | "unknown"
    gender_confidence: float = 0.0        # 0..1 how sure we are
    speaking_rate:   float = 1.0
    pitch_estimate:  float = 120.0        # Hz
    energy_level:    str   = "medium"
    turn_count:      int   = 0            # how many turns this speaker has had
    # Gender override: if user sets manually, never auto-override
    gender_locked:   bool  = False


class SpeakerProfileServer:
    """
    Manages two independent speaker profiles.
    Gender detection uses zero-crossing rate as a pitch proxy.
    Gender is stored per speaker and passed to NMT agent
    to produce correct Hindi grammatical forms.
    """

    # Pitch thresholds for gender estimation
    # Female fundamental frequency typically 165-255 Hz
    # Male fundamental frequency typically 85-155 Hz
    FEMALE_PITCH_MIN = 165.0
    MALE_PITCH_MAX   = 155.0

    def __init__(self):
        self._profiles: Dict[str, SpeakerProfile] = {
            "A": SpeakerProfile(
                speaker_id="A",
                name=SPEAKER_A_NAME,
                gender=SPEAKER_A_GENDER if SPEAKER_A_GENDER != "auto" else "unknown",
                gender_locked=(SPEAKER_A_GENDER != "auto")
            ),
            "B": SpeakerProfile(
                speaker_id="B",
                name=SPEAKER_B_NAME,
                gender=SPEAKER_B_GENDER if SPEAKER_B_GENDER != "auto" else "unknown",
                gender_locked=(SPEAKER_B_GENDER != "auto")
            )
        }
        self._active_speaker: str = "A"

    # ── Active speaker control ────────────────────────────────────────────────

    def set_active_speaker(self, speaker_id: str):
        """Called by orchestrator when turn switches."""
        if speaker_id in self._profiles:
            self._active_speaker = speaker_id

    def get_active_speaker_id(self) -> str:
        return self._active_speaker

    def get_active_profile(self) -> SpeakerProfile:
        return self._profiles[self._active_speaker]

    def get_profile(self, speaker_id: str) -> SpeakerProfile:
        return self._profiles.get(speaker_id, self._profiles["A"])

    # ── Gender detection ──────────────────────────────────────────────────────

    def update_from_audio(self, audio_np: np.ndarray,
                          sample_rate: int = AUDIO_SAMPLE_RATE,
                          speaker_id: str = None):
        """
        Update speaker profile from audio.
        Estimates gender using zero-crossing rate as a pitch proxy.
        Only updates gender if not manually locked.
        """
        sid     = speaker_id or self._active_speaker
        profile = self._profiles[sid]

        if audio_np is None or len(audio_np) == 0:
            return

        audio_np = audio_np.astype(np.float32)
        duration = len(audio_np) / sample_rate

        if duration < 0.5:
            return

        # ── Pitch estimation via zero-crossing rate ───────────────────────────
        # Zero crossings per second / 2 ≈ fundamental frequency
        zero_crossings = np.where(np.diff(np.signbit(audio_np)))[0]
        if len(zero_crossings) > 10:
            zcr               = len(zero_crossings) / duration
            pitch_hz          = zcr / 2
            pitch_hz          = max(60.0, min(400.0, pitch_hz))
            profile.pitch_estimate = pitch_hz

            # Update gender with confidence if not locked
            if not profile.gender_locked:
                if pitch_hz >= self.FEMALE_PITCH_MIN:
                    new_gender     = "female"
                    new_confidence = min(1.0, (pitch_hz - self.FEMALE_PITCH_MIN) / 50.0 + 0.6)
                elif pitch_hz <= self.MALE_PITCH_MAX:
                    new_gender     = "male"
                    new_confidence = min(1.0, (self.MALE_PITCH_MAX - pitch_hz) / 40.0 + 0.6)
                else:
                    # Ambiguous range 155-165 Hz
                    new_gender     = profile.gender  # keep previous
                    new_confidence = 0.4

                # Only update if new reading is more confident
                if new_confidence > profile.gender_confidence:
                    profile.gender            = new_gender
                    profile.gender_confidence = round(new_confidence, 2)

        # ── Speaking rate ─────────────────────────────────────────────────────
        rms = float(np.sqrt(np.mean(audio_np ** 2)))
        if duration < 3.0:
            profile.speaking_rate = 1.1
        elif duration > 7.0:
            profile.speaking_rate = 0.9
        else:
            profile.speaking_rate = 1.0

        if rms < 0.02:
            profile.energy_level = "low"
        elif rms > 0.15:
            profile.energy_level = "high"
        else:
            profile.energy_level = "medium"

        profile.turn_count += 1

    # ── Gender override (from UI) ─────────────────────────────────────────────

    def set_gender_manually(self, speaker_id: str, gender: str):
        """
        Called from Streamlit UI when user manually sets gender.
        Locks the gender so audio-based detection cannot override it.
        """
        if speaker_id in self._profiles:
            self._profiles[speaker_id].gender        = gender
            self._profiles[speaker_id].gender_locked = True
            self._profiles[speaker_id].gender_confidence = 1.0

    # ── TTS params ────────────────────────────────────────────────────────────

    def get_tts_params(self, speaker_id: str = None) -> dict:
        sid     = speaker_id or self._active_speaker
        profile = self._profiles[sid]
        return {
            "speed":  profile.speaking_rate,
            "gender": profile.gender
        }

    # ── Gender prompt for NMT ─────────────────────────────────────────────────

    def get_gender_instruction(self, speaker_id: str = None) -> str:
        """
        Returns a Hindi grammar instruction string for the NMT agent.
        This is the core of gender-aware translation.

        Hindi grammar rules injected:
        - Verb endings change: male → ा/े, female → ी/ें
        - Adjectives change: male → ा, female → ी
        - Self-reference changes: male → मैं थका, female → मैं थकी
        """
        sid     = speaker_id or self._active_speaker
        profile = self._profiles[sid]
        gender  = profile.gender

        if gender == "female":
            return (
                "IMPORTANT — The speaker is FEMALE. "
                "Apply feminine grammatical forms throughout the Hindi translation. "
                "Rules: "
                "(1) First-person verbs end in ी not ा — e.g. 'मैं थकी हूँ' not 'मैं थका हूँ'. "
                "(2) Self-describing adjectives are feminine — e.g. 'मैं खुश हूँ' stays same but "
                "'मैं तैयार हूँ' (neutral), 'मैं अच्छी हूँ' (feminine). "
                "(3) Past tense must use feminine agreement — e.g. 'मैं गई' not 'मैं गया'. "
                "(4) Honorific forms should be feminine where applicable."
            )
        elif gender == "male":
            return (
                "IMPORTANT — The speaker is MALE. "
                "Apply masculine grammatical forms throughout the Hindi translation. "
                "Rules: "
                "(1) First-person verbs end in ा not ी — e.g. 'मैं थका हूँ' not 'मैं थकी हूँ'. "
                "(2) Past tense must use masculine agreement — e.g. 'मैं गया' not 'मैं गई'. "
                "(3) Self-describing adjectives are masculine — e.g. 'मैं अच्छा हूँ'."
            )
        else:
            return (
                "The speaker's gender is unknown. "
                "Use gender-neutral forms where possible. "
                "If the sentence requires a gendered form, default to masculine "
                "and note this may need correction."
            )

    def get_all_profiles(self) -> Dict[str, SpeakerProfile]:
        return dict(self._profiles)

    def reset(self):
        """Reset profiles but keep gender locks set by user."""
        for pid, profile in self._profiles.items():
            profile.turn_count    = 0
            profile.speaking_rate = 1.0
            profile.energy_level  = "medium"
            if not profile.gender_locked:
                profile.gender            = "unknown"
                profile.gender_confidence = 0.0