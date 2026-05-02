"""
Audio recording and playback utilities.
Tuned for Windows + sounddevice + standard laptop microphone.
"""
import io
import numpy as np
import sounddevice as sd
import soundfile as sf
from config import AUDIO_SAMPLE_RATE, AUDIO_MAX_DURATION


def record_audio(duration_s: float = AUDIO_MAX_DURATION,
                 sample_rate: int = AUDIO_SAMPLE_RATE) -> np.ndarray:
    """
    Record from default microphone for duration_s seconds.
    Returns float32 mono numpy array.
    Raises RuntimeError with a user-friendly message on failure.
    """
    try:
        frames = int(duration_s * sample_rate)
        audio  = sd.rec(
            frames,
            samplerate=sample_rate,
            channels=1,
            dtype=np.float32,
            blocking=True          # wait until done (simpler for Streamlit)
        )
        return audio.flatten()
    except sd.PortAudioError as e:
        raise RuntimeError(
            f"Microphone not found or permission denied.\n"
            f"Check Windows Settings → Privacy → Microphone.\nError: {e}"
        ) from e
    except Exception as e:
        raise RuntimeError(f"Audio recording failed: {e}") from e


def numpy_to_wav_bytes(audio_np: np.ndarray, sample_rate: int) -> bytes:
    """
    Convert float32 numpy array to WAV bytes for st.audio().
    Handles both mono and stereo inputs safely.
    """
    if audio_np is None or len(audio_np) == 0:
        audio_np = np.zeros(100, dtype=np.float32)

    audio_np = np.asarray(audio_np, dtype=np.float32).flatten()

    # Clip to prevent distortion
    audio_np = np.clip(audio_np, -1.0, 1.0)

    buf = io.BytesIO()
    sf.write(buf, audio_np, sample_rate, format="WAV", subtype="FLOAT")
    buf.seek(0)
    return buf.read()