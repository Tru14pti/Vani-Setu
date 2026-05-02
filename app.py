"""
RST-MAS — Bidirectional two-speaker Streamlit app
Speaker A: speaks English → B hears Hindi
Speaker B: speaks Hindi   → A hears English
"""
# app.py — top of file, after the warnings suppression block
import warnings
import logging
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
logging.getLogger("transformers").setLevel(logging.ERROR)

import streamlit as st
import numpy as np
from config import SPEAKER_CONFIG    # ← add here, remove from line 176
st.set_page_config(
    page_title="RST-MAS | EN↔HI",
    page_icon="🔄",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.box-en  { background:#EBF4FF; border-left:4px solid #2B6CB0;
           padding:10px 14px; border-radius:6px; margin:4px 0; }
.box-hi  { background:#E6FFED; border-left:4px solid #276749;
           padding:10px 14px; border-radius:6px; font-size:16px;
           margin:4px 0; }
.box-raw { background:#FFFFF0; border-left:4px solid #B7791F;
           padding:8px 12px; border-radius:6px; font-size:12px;
           color:#744210; margin:4px 0; }
.err-box { background:#FFF5F5; border-left:4px solid #C53030;
           padding:10px 14px; border-radius:6px; margin:4px 0; }
.sp-a    { background:#EBF4FF; color:#2B6CB0; border-radius:8px;
           padding:3px 10px; font-size:12px; font-weight:500; }
.sp-b    { background:#F0FFF4; color:#276749; border-radius:8px;
           padding:3px 10px; font-size:12px; font-weight:500; }
.dir-badge { background:#FAEEDA; color:#744210; border-radius:99px;
             padding:2px 8px; font-size:11px; }
.gap-badge { background:#FEFCBF; color:#744210; border-radius:99px;
             padding:2px 8px; font-size:11px; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading RST-MAS pipeline...")
def load_pipeline():
    from pipeline.orchestrator import RST_MAS_Orchestrator
    return RST_MAS_Orchestrator()


# Session state
for k, v in {
    "history": [], "utt_id": 0,
    "active_speaker": "A",
    "last_result": None, "rec_error": ""
}.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ══════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════
with st.sidebar:
    st.title("⚙️ Settings")

    st.subheader("Recording")
    rec_duration = st.slider("Duration (s)", 3, 15, 7)

    st.divider()
    st.subheader("Speaker names")
    name_a = st.text_input("Speaker A name", value="Speaker A")
    name_b = st.text_input("Speaker B name", value="Speaker B")
    if st.button("Apply names", use_container_width=True):
        orch = load_pipeline()
        orch.speaker_prof._profiles["A"].name = name_a
        orch.speaker_prof._profiles["B"].name = name_b
        st.success("Names updated.")

    st.divider()
    st.subheader("Gender (for Hindi grammar)")
    g_a = st.selectbox("Speaker A gender", ["auto", "female", "male"])
    g_b = st.selectbox("Speaker B gender", ["auto", "female", "male"])
    if st.button("Apply gender", use_container_width=True):
        orch = load_pipeline()
        if g_a != "auto":
            orch.speaker_prof.set_gender_manually("A", g_a)
        if g_b != "auto":
            orch.speaker_prof.set_gender_manually("B", g_b)
        st.success("Gender applied.")

    st.divider()
    st.subheader("Term lock (EN↔HI)")
    col_e, col_h = st.columns(2)
    with col_e:
        lock_en = st.text_input("English", placeholder="hospital",
                                label_visibility="collapsed")
    with col_h:
        lock_hi = st.text_input("Hindi", placeholder="अस्पताल",
                                label_visibility="collapsed")
    if st.button("Lock term", use_container_width=True):
        if lock_en.strip() and lock_hi.strip():
            orch = load_pipeline()
            orch.shared_ctx.lock_term(lock_en.strip(), lock_hi.strip())
            orch.bilingual.add_entry(lock_en.strip(), lock_hi.strip(),
                                     confidence=1.0)
            st.success(f"Locked: {lock_en} ↔ {lock_hi}")

    st.divider()
    if st.button("🗑️ Clear session", use_container_width=True):
        orch = load_pipeline()
        orch.shared_ctx.clear()
        orch.speaker_prof.reset()
        st.session_state.update({
            "history": [], "utt_id": 0,
            "active_speaker": "A", "last_result": None
        })
        st.success("Cleared.")


# ══════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════
st.title("🔄 RST-MAS — Bidirectional EN↔HI Translator")
st.caption(
    "Speaker A speaks English → Speaker B hears Hindi  |  "
    "Speaker B speaks Hindi → Speaker A hears English"
)

# ── Direction legend ──────────────────────────────────────────────────────────
leg1, leg2, leg3 = st.columns(3)
with leg1:
    st.markdown(
        '<span class="sp-a">Speaker A</span> speaks '
        '<span class="dir-badge">English 🇬🇧</span>',
        unsafe_allow_html=True
    )
with leg2:
    st.markdown(
        '<span class="sp-b">Speaker B</span> speaks '
        '<span class="dir-badge">Hindi 🇮🇳</span>',
        unsafe_allow_html=True
    )
with leg3:
    orch     = load_pipeline()
    profiles = orch.speaker_prof.get_all_profiles()
    for sid, p in profiles.items():
        bc = "sp-a" if sid == "A" else "sp-b"
        st.markdown(
            f'<span class="{bc}">{p.name}</span> · '
            f'gender: {p.gender} · turns: {p.turn_count}',
            unsafe_allow_html=True
        )

st.divider()

# ── Speaker selector + record ─────────────────────────────────────────────────
col_sel, col_rec, col_out = st.columns([1, 2, 3], gap="medium")

with col_sel:
    st.subheader("Who is speaking?")
    spk = st.radio(
        "Speaker",
        ["A", "B"],
        index=0 if st.session_state.active_speaker == "A" else 1,
        format_func=lambda x: (
            f"A — English speaker"
            if x == "A" else "B — Hindi speaker"
        ),
        label_visibility="collapsed"
    )
    st.session_state.active_speaker = spk

    p  = profiles[spk]
    bc = "sp-a" if spk == "A" else "sp-b"
   
    cfg = SPEAKER_CONFIG[spk]
    st.markdown(
        f'<div class="{bc}" style="margin-top:8px;padding:8px;">'
        f'{p.name}<br>'
        f'Speaks: <b>{cfg["nmt_source"]}</b><br>'
        f'Output: <b>{cfg["nmt_target"]}</b><br>'
        f'Gender: {p.gender}</div>',
        unsafe_allow_html=True
    )

with col_rec:
    st.subheader("Record")

    lang_hint = "English" if spk == "A" else "Hindi"
    st.caption(f"Speak in {lang_hint} for up to {rec_duration}s")

    if st.button("▶️ Start Recording", type="primary",
                 use_container_width=True):
        st.session_state.rec_error = ""

        with st.spinner(f"🔴 Recording {rec_duration}s — speak {lang_hint} now..."):
            try:
                from utils.audio_utils import record_audio
                audio_np = record_audio(duration_s=rec_duration)
            except RuntimeError as e:
                st.session_state.rec_error = str(e)
                audio_np = None

        if audio_np is not None:
            uid = str(st.session_state.utt_id)
            st.session_state.utt_id += 1

            with st.spinner("⚙️ Processing..."):
                result = orch.translate_speech(
                    audio_np,
                    utterance_id=uid,
                    speaker_id=st.session_state.active_speaker
                )

            st.session_state.last_result = result
            if result["status"] == "ok":
                st.session_state.history.insert(0, result)

        st.rerun()

    if st.session_state.rec_error:
        st.markdown(
            f'<div class="err-box">❌ {st.session_state.rec_error}</div>',
            unsafe_allow_html=True
        )

with col_out:
    st.subheader("Output")
    r = st.session_state.last_result

    if r and r["status"] == "ok":
        direction = r.get("direction", "")
        src_lang  = r.get("source_lang", "en")
        tgt_lang  = r.get("target_lang", "hi")
        src_bc    = "sp-a" if r["speaker_id"] == "A" else "sp-b"
        lst_bc    = "sp-b" if r["listener_id"] == "B" else "sp-a"

        # Who spoke, what direction
        st.markdown(
            f'<span class="{src_bc}">{r["speaker_name"]}</span> said '
            f'<span class="dir-badge">{direction}</span> '
            f'→ <span class="{lst_bc}">{r["listener_name"]}</span> hears',
            unsafe_allow_html=True
        )

        # Source box
        box_class = "box-en" if src_lang == "en" else "box-hi"
        st.markdown(
            f'<div class="{box_class}">'
            f'<b>{"English" if src_lang=="en" else "Hindi"} '
            f'(what {r["speaker_name"]} said):</b><br>'
            f'{r["source_text"]}</div>',
            unsafe_allow_html=True
        )

        # Show raw ASR if gap filling changed it
        raw = r.get("raw_asr_text", "")
        if raw and raw != r["source_text"]:
            st.markdown(
                f'<div class="box-raw">'
                f'🔧 Original ASR: {raw}</div>',
                unsafe_allow_html=True
            )

        # Translated box
        out_box = "box-hi" if tgt_lang == "hi" else "box-en"
        st.markdown(
            f'<div class="{out_box}">'
            f'<b>{"Hindi" if tgt_lang=="hi" else "English"} '
            f'(what {r["listener_name"]} hears):</b><br>'
            f'{r["translated_text"]}</div>',
            unsafe_allow_html=True
        )

        # Audio playback
        if len(r["output_audio_np"]) > 500:
            from utils.audio_utils import numpy_to_wav_bytes
            wav = numpy_to_wav_bytes(
                r["output_audio_np"],
                r["output_sample_rate"]
            )
            st.audio(wav, format="audio/wav", autoplay=True)

        # Metrics
        m  = r.get("metrics", {})
        gf = r.get("gap_fill", {})
        st.caption(
            f"Latency: {m.get('latency_ms',0)/1000:.1f}s · "
            f"ASR conf: {m.get('asr_confidence',0):.2f} · "
            f"NMT: {r.get('provider','—')} · "
            f"TTS: {r.get('tts_provider','—')}"
            + (f" · 🔧 {gf['gaps_filled']}/{gf['gaps_found']} gaps filled"
               if gf.get("gaps_found", 0) > 0 else "")
        )

    elif r:
        msgs = {
            "no_speech":           "No speech detected.",
            "asr_failed":          "ASR failed.",
            "quality_gate_failed": "Audio too noisy — speak clearly.",
            "nmt_failed":          "Translation failed — check GROQ_API_KEY.",
            "tts_failed":          "Speech synthesis failed."
        }
        st.markdown(
            f'<div class="err-box">❌ {msgs.get(r["status"], r["status"])}</div>',
            unsafe_allow_html=True
        )
    else:
        st.info("Select a speaker and press Record.")

# ── Conversation history ──────────────────────────────────────────────────────
if st.session_state.history:
    st.divider()
    st.subheader("💬 Full conversation")

    for i, item in enumerate(st.session_state.history[:12]):
        sid      = item.get("speaker_id", "A")
        bc       = "sp-a" if sid == "A" else "sp-b"
        src_lang = item.get("source_lang", "en")
        tgt_lang = item.get("target_lang", "hi")
        preview  = item.get("source_text", "")[:45]

        with st.expander(
            f'{item["speaker_name"]}: {preview}... '
            f'({src_lang.upper()}→{tgt_lang.upper()})',
            expanded=(i == 0)
        ):
            c1, c2 = st.columns(2)
            with c1:
                box = "box-en" if src_lang == "en" else "box-hi"
                lang_label = "English" if src_lang == "en" else "Hindi"
                st.markdown(
                    f'<div class="{box}"><b>{lang_label} '
                    f'({item["speaker_name"]}):</b><br>'
                    f'{item["source_text"]}</div>',
                    unsafe_allow_html=True
                )
            with c2:
                box = "box-hi" if tgt_lang == "hi" else "box-en"
                lang_label = "Hindi" if tgt_lang == "hi" else "English"
                lst_name   = item.get("listener_name",
                                      "Speaker B" if sid == "A" else "Speaker A")
                st.markdown(
                    f'<div class="{box}"><b>{lang_label} '
                    f'({lst_name} hears):</b><br>'
                    f'{item["translated_text"]}</div>',
                    unsafe_allow_html=True
                )
            m = item.get("metrics", {})
            st.caption(
                f"Latency: {m.get('latency_ms',0)/1000:.1f}s · "
                f"Gender: {item.get('speaker_gender','—')} · "
                f"Provider: {item.get('provider','—')}"
            )

    with st.expander("🧠 Shared context — MCP Server 3"):
        hist = orch.shared_ctx.get_combined_history_display()
        for turn in hist:
            sid  = turn.get("speaker_id","A")
            bc   = "sp-a" if sid == "A" else "sp-b"
            src  = turn.get("source_lang","en").upper()
            tgt  = turn.get("target_lang","hi").upper()
            st.markdown(
                f'<span class="{bc}">{turn["role"]}</span> '
                f'[{src}]: {turn.get("source_text","")} '
                f'→ [{tgt}]: {turn.get("translated_text","")}',
                unsafe_allow_html=True
            )