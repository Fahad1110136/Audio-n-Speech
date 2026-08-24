import os
import re
import time
import shutil
import hashlib
import inspect
import uuid
from datetime import datetime

import streamlit as st

from src import config
from src import stt, tts, llm, rag, chat_store

# Optional live mic recorder (listed in requirements.txt).
# The app still works with file-upload-only audio if this isn't installed.
try:
    from audio_recorder_streamlit import audio_recorder
    _HAS_MIC_RECORDER = True
except ImportError:
    _HAS_MIC_RECORDER = False


# ============================================================================
# Page config
# ============================================================================
st.set_page_config(
    page_title="Audio & Speech Conversational Assistant",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================================
# Constants
# ============================================================================
ALLOWED_UPLOAD_EXTENSIONS = {".pdf", ".txt", ".md"}
ALLOWED_AUDIO_EXTENSIONS = ["wav", "mp3", "m4a", "ogg", "flac"]
MAX_UPLOAD_MB = 40
MIN_SECONDS_BETWEEN_MESSAGES = 1.5

OUTPUT_AUDIO_DIR = "output_audio"   # spoken answers
TEMP_AUDIO_DIR = "temp_audio"       # recorded / uploaded voice questions

os.makedirs(config.DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_AUDIO_DIR, exist_ok=True)
os.makedirs(TEMP_AUDIO_DIR, exist_ok=True)


# ============================================================================
# Helpers
# ============================================================================
def secure_filename(filename: str) -> str:
    filename = os.path.basename(filename)
    filename = re.sub(r"[^A-Za-z0-9_.\-]", "_", filename)
    return filename or f"upload_{int(time.time())}"


def indexes_exist() -> bool:
    persist_dir = config.VECTORSTORE_DIR
    return os.path.isdir(persist_dir) and len(os.listdir(persist_dir)) > 0


def groq_key_configured() -> bool:
    return bool(config.GROQ_API_KEY)


def save_uploaded_files(uploaded_files) -> list:
    os.makedirs(config.DATA_DIR, exist_ok=True)
    saved = []
    for uf in uploaded_files:
        ext = os.path.splitext(uf.name)[1].lower()
        if ext not in ALLOWED_UPLOAD_EXTENSIONS:
            st.warning(f"Skipped '{uf.name}': unsupported file type ({ext}).")
            continue

        size_mb = len(uf.getvalue()) / (1024 * 1024)
        if size_mb > MAX_UPLOAD_MB:
            st.warning(f"Skipped '{uf.name}': exceeds {MAX_UPLOAD_MB} MB limit.")
            continue

        safe_name = secure_filename(uf.name)
        dest_path = os.path.join(config.DATA_DIR, safe_name)

        if os.path.exists(dest_path):
            stem, ext2 = os.path.splitext(safe_name)
            safe_name = f"{stem}_{int(time.time())}{ext2}"
            dest_path = os.path.join(config.DATA_DIR, safe_name)

        with open(dest_path, "wb") as f:
            f.write(uf.getvalue())
        saved.append(safe_name)
    return saved


def rebuild_index():
    rag.build_vectorstore(data_dir=config.DATA_DIR, persist_dir=config.VECTORSTORE_DIR)


def delete_index():
    if os.path.isdir(config.VECTORSTORE_DIR):
        shutil.rmtree(config.VECTORSTORE_DIR)


_TTS_SUPPORTS_MODE = "mode" in inspect.signature(tts.synthesize_speech).parameters


def call_tts(text: str, output_path: str, mode: str) -> str:
    """Wrapper that works whether or not src/tts.py's synthesize_speech()
    accepts a `mode` kwarg (older versions of that file only read
    config.TTS_MODE globally)."""
    if _TTS_SUPPORTS_MODE:
        return tts.synthesize_speech(text, output_path=output_path, mode=mode)

    original_mode = config.TTS_MODE
    config.TTS_MODE = mode
    try:
        return tts.synthesize_speech(text, output_path=output_path)
    finally:
        config.TTS_MODE = original_mode


_STT_SUPPORTS_MODE = "mode" in inspect.signature(stt.transcribe_audio).parameters


def call_stt(audio_path: str, mode: str) -> str:
    """Same tolerance as call_tts(), for src/stt.py's transcribe_audio()."""
    if _STT_SUPPORTS_MODE:
        return stt.transcribe_audio(audio_path, mode=mode)

    original_mode = config.STT_MODE
    config.STT_MODE = mode
    try:
        return stt.transcribe_audio(audio_path)
    finally:
        config.STT_MODE = original_mode


_RAG_SUPPORTS_LLM_MODE = "llm_mode" in inspect.signature(rag.rag_answer).parameters


def call_rag_answer(query_text: str, k: int, mode: str) -> dict:
    """Same tolerance as call_tts()/call_stt(), for src/rag.py's rag_answer()."""
    if _RAG_SUPPORTS_LLM_MODE:
        return rag.rag_answer(query_text, k=k, llm_mode=mode)

    original_mode = config.LLM_MODE
    config.LLM_MODE = mode
    try:
        return rag.rag_answer(query_text, k=k)
    finally:
        config.LLM_MODE = original_mode


def _make_chat_title(messages: list) -> str:
    for m in messages:
        if m.get("role") == "user" and m.get("content"):
            text = m["content"].strip()
            return text[:40] + ("..." if len(text) > 40 else "")
    return "New Chat"


def save_current_chat() -> None:
    if not st.session_state.messages:
        return
    chat_store.save_chat(
        st.session_state.current_chat_id,
        _make_chat_title(st.session_state.messages),
        st.session_state.messages,
    )


def switch_to_chat(chat_id: str) -> None:
    data = chat_store.load_chat(chat_id)
    st.session_state.messages = data.get("messages", [])
    st.session_state.current_chat_id = chat_id
    st.session_state._had_messages_before = bool(st.session_state.messages)
    st.query_params["chat_id"] = chat_id


def start_new_chat() -> None:
    new_id = chat_store.create_chat()
    st.session_state.current_chat_id = new_id
    st.session_state.messages = []
    st.session_state._had_messages_before = False
    st.query_params["chat_id"] = new_id


# ============================================================================
# Core query pipeline — every query gets a TEXT answer + a spoken AUDIO answer
# ============================================================================
def handle_query(query_text: str, input_mode: str = "text") -> None:
    query_text = (query_text or "").strip()
    if not query_text:
        return

    now = time.time()
    if now - st.session_state.last_msg_time < MIN_SECONDS_BETWEEN_MESSAGES:
        st.toast("Please wait a moment before sending another message ⏳")
        return
    st.session_state.last_msg_time = now

    st.session_state.messages.append({
        "role": "user",
        "content": query_text,
        "input_mode": input_mode,
    })

    answer, sources, audio_path = None, [], None

    with st.spinner("Retrieving context and generating your answer ..."):
        try:
            if not indexes_exist():
                raise RuntimeError(
                    "No knowledge base found yet. Upload documents and click "
                    "'⚙️ (Re)build Knowledge Base' in the sidebar first."
                )
            result = call_rag_answer(
                query_text,
                k=st.session_state.retrieval_k,
                mode=st.session_state.llm_mode,
            )
            answer = result["answer"]
            sources = result["sources"]
        except Exception as e:
            answer = f"⚠️ Sorry, I couldn't answer that: {e}"
            sources = []

        # Always try to produce a spoken version of the answer too.
        tts_error = None
        try:
            fname = f"{st.session_state.current_chat_id}_{uuid.uuid4().hex[:8]}.wav"
            out_path = os.path.join(OUTPUT_AUDIO_DIR, fname)
            audio_path = call_tts(answer, out_path, st.session_state.tts_mode)
        except Exception as e:
            audio_path = None
            tts_error = str(e)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
        "audio_path": audio_path,
        "tts_error": tts_error,
    })

    save_current_chat()
    st.rerun()


def handle_audio_query(audio_bytes: bytes, suffix: str = ".wav") -> None:
    if not audio_bytes:
        return

    tmp_path = os.path.join(TEMP_AUDIO_DIR, f"query_{uuid.uuid4().hex[:8]}{suffix}")
    with open(tmp_path, "wb") as f:
        f.write(audio_bytes)

    with st.spinner("Transcribing your voice ..."):
        try:
            transcript = call_stt(tmp_path, st.session_state.stt_mode)
        except Exception as e:
            st.error(f"Could not transcribe audio: {e}")
            return

    if not transcript or not transcript.strip():
        st.warning("Didn't catch any speech in that recording — please try again.")
        return

    handle_query(transcript, input_mode="audio")


# ============================================================================
# Session state
# ============================================================================
if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {role, content, sources, audio_path, input_mode}
if "last_msg_time" not in st.session_state:
    st.session_state.last_msg_time = 0.0
if "llm_mode" not in st.session_state:
    st.session_state.llm_mode = config.LLM_MODE
if "stt_mode" not in st.session_state:
    st.session_state.stt_mode = config.STT_MODE
if "tts_mode" not in st.session_state:
    st.session_state.tts_mode = config.TTS_MODE
if "retrieval_k" not in st.session_state:
    st.session_state.retrieval_k = 4
if "show_sources" not in st.session_state:
    st.session_state.show_sources = True
if "_renaming_chat_id" not in st.session_state:
    st.session_state._renaming_chat_id = None
if "_had_messages_before" not in st.session_state:
    st.session_state._had_messages_before = False

if "current_chat_id" not in st.session_state:
    _existing_ids = {c["id"] for c in chat_store.list_chats()}
    _qp_chat_id = st.query_params.get("chat_id")
    if _qp_chat_id and _qp_chat_id in _existing_ids:
        st.session_state.current_chat_id = _qp_chat_id
        st.session_state.messages = chat_store.load_chat(_qp_chat_id).get("messages", [])
        st.session_state._had_messages_before = bool(st.session_state.messages)
    else:
        st.session_state.current_chat_id = chat_store.create_chat()
        st.query_params["chat_id"] = st.session_state.current_chat_id

# If the current chat was emptied out (e.g. after delete), start fresh next time.
if not st.session_state.messages and st.session_state._had_messages_before:
    start_new_chat()


# ============================================================================
# Global styling — ChatGPT-like bubbles, matches .streamlit/config.toml theme
# ============================================================================
st.markdown(
    """
    <style>
    section[data-testid="stChatMessageContent"] p { font-size: 1.02rem; line-height: 1.7; }
    .source-box {
        background: rgba(16,163,127,0.06);
        border: 1px solid rgba(16,163,127,0.18);
        border-radius: 10px;
        padding: 10px 14px;
        margin-bottom: 8px;
        font-size: 0.85rem;
    }
    .badge {
        display: inline-block; padding: 2px 10px; border-radius: 999px;
        font-size: 0.72rem; font-weight: 600; margin-right: 6px;
    }
    .badge-green { background: #16412f; color: #6ee7a8; }
    .badge-amber { background: #4a3410; color: #f7c873; }
    .badge-blue  { background: #123a4a; color: #7cd4f7; }
    div[data-testid="InputInstructions"] { display: none !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================================
# Sidebar
# ============================================================================
with st.sidebar:
    st.markdown("## 🎙️ Audio & Speech Assistant")
    st.caption("Retrieve · Generate · Speak")

    if st.button("🆕 New Chat", use_container_width=True):
        start_new_chat()
        st.rerun()

    st.divider()

    # ---- Chat history ----
    st.markdown("### 🕘 Chat History")
    _chats = chat_store.list_chats()

    if _chats:
        for _chat in _chats:
            _chat_id = _chat["id"]
            _label = _chat.get("title", "New Chat")
            _is_current = _chat_id == st.session_state.current_chat_id

            if st.session_state._renaming_chat_id == _chat_id:
                _new_title = st.text_input(
                    "Rename",
                    value=_label,
                    key=f"rename_input_{_chat_id}",
                    label_visibility="collapsed",
                )
                _rcol1, _rcol2 = st.columns([1, 1])
                with _rcol1:
                    if st.button("✅ Save", key=f"rename_save_{_chat_id}", use_container_width=True):
                        chat_store.rename_chat(_chat_id, _new_title.strip() or "New Chat")
                        st.session_state._renaming_chat_id = None
                        st.rerun()
                with _rcol2:
                    if st.button("❌ Cancel", key=f"rename_cancel_{_chat_id}", use_container_width=True):
                        st.session_state._renaming_chat_id = None
                        st.rerun()
            else:
                _button_label = f"● {_label}" if _is_current else f"○ {_label}"
                _c1, _c2, _c3 = st.columns([5, 2, 2])
                with _c1:
                    if st.button(_button_label, key=f"hist_{_chat_id}", use_container_width=True):
                        switch_to_chat(_chat_id)
                        st.rerun()
                with _c2:
                    if st.button("✏️", key=f"rename_{_chat_id}", use_container_width=True):
                        st.session_state._renaming_chat_id = _chat_id
                        st.rerun()
                with _c3:
                    if st.button("🗑️", key=f"delete_{_chat_id}", use_container_width=True):
                        chat_store.delete_chat(_chat_id)
                        if st.session_state.current_chat_id == _chat_id:
                            start_new_chat()
                        st.rerun()
    else:
        st.caption("No saved chats yet")

    st.divider()

    # ---- Knowledge base status ----
    if indexes_exist():
        try:
            _n_docs = len([
                f for f in os.listdir(config.DATA_DIR)
                if f.lower().endswith((".pdf", ".txt", ".md"))
            ])
        except Exception:
            _n_docs = 0
        st.markdown('<span class="badge badge-green">● Knowledge base ready</span>', unsafe_allow_html=True)
        st.caption(f"{_n_docs} document(s) indexed")
    else:
        st.markdown('<span class="badge badge-amber">● No knowledge base found</span>', unsafe_allow_html=True)
        st.caption("Upload documents and build the index below")

    st.divider()

    # ---- Document upload / ingestion ----
    st.markdown("### 📚 Documents")
    _uploaded = st.file_uploader(
        "Upload (.pdf / .txt / .md)",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        key="doc_uploader",
    )
    if _uploaded and st.button("💾 Save Documents", use_container_width=True):
        _saved = save_uploaded_files(_uploaded)
        if _saved:
            st.success(f"Saved {len(_saved)} file(s) to '{config.DATA_DIR}/'.")

    try:
        os.makedirs(config.DATA_DIR, exist_ok=True)
        _existing_files = sorted(
            f for f in os.listdir(config.DATA_DIR)
            if f.lower().endswith((".pdf", ".txt", ".md"))
        )
    except Exception:
        _existing_files = []

    if "_viewing_file" not in st.session_state:
        st.session_state._viewing_file = None

    if _existing_files:
        with st.expander(f"📂 View uploaded files ({len(_existing_files)})"):
            for _f in _existing_files:
                _fpath = os.path.join(config.DATA_DIR, _f)
                try:
                    _size_kb = os.path.getsize(_fpath) / 1024
                    _size_label = f"{_size_kb:.1f} KB" if _size_kb < 1024 else f"{_size_kb/1024:.1f} MB"
                except Exception:
                    _size_label = "—"

                _is_open = st.session_state._viewing_file == _f
                _col1, _col2 = st.columns([3, 3])
                with _col1:
                    st.markdown(f"📄 **{_f}**  \n`{_size_label}`")
                with _col2:
                    _btn_label = "❌ Close" if _is_open else "🔎 View"
                    if st.button(_btn_label, key=f"toggle_{_f}", use_container_width=True):
                        st.session_state._viewing_file = None if _is_open else _f
                        st.rerun()

                if _is_open:
                    _ext = os.path.splitext(_f)[1].lower()
                    try:
                        if _ext == ".pdf":
                            import base64
                            with open(_fpath, "rb") as _fh:
                                _b64 = base64.b64encode(_fh.read()).decode("utf-8")
                            st.markdown(
                                f'<iframe src="data:application/pdf;base64,{_b64}" '
                                f'width="100%" height="450" style="border:1px solid rgba(0,0,0,0.1); border-radius:8px;"></iframe>',
                                unsafe_allow_html=True,
                            )
                        else:
                            with open(_fpath, "r", encoding="utf-8", errors="replace") as _fh:
                                _content = _fh.read()
                            st.text_area(
                                f"Content of {_f}", value=_content, height=250,
                                key=f"content_{_f}", disabled=True,
                            )
                    except Exception as _e:
                        st.error(f"Could not preview file: {_e}")
                st.divider()
    else:
        st.caption("No documents uploaded yet")

    if st.button("⚙️ (Re)build Knowledge Base", use_container_width=True):
        with st.spinner("Chunking, embedding, and indexing documents ..."):
            try:
                rebuild_index()
                st.success("Knowledge base built successfully!")
            except Exception as e:
                st.error(f"Indexing failed: {e}")

    with st.expander("⚠️ Danger zone"):
        if st.button("🗑️ Delete Knowledge Base", use_container_width=True):
            delete_index()
            st.success("Knowledge base deleted.")

    st.divider()

    # ---- Voice & model settings ----
    st.markdown("### 🛠️ Voice & Model Settings")

    _stt_options = ["whisperx", "groq"]
    st.session_state.stt_mode = st.selectbox(
        "Speech-to-Text engine",
        _stt_options,
        index=_stt_options.index(st.session_state.stt_mode) if st.session_state.stt_mode in _stt_options else 0,
    )

    _llm_options = ["ollama", "groq"]
    st.session_state.llm_mode = st.selectbox(
        "LLM engine",
        _llm_options,
        index=_llm_options.index(st.session_state.llm_mode) if st.session_state.llm_mode in _llm_options else 0,
    )

    _tts_options = ["piper", "groq"]
    st.session_state.tts_mode = st.selectbox(
        "Text-to-Speech engine",
        _tts_options,
        index=_tts_options.index(st.session_state.tts_mode) if st.session_state.tts_mode in _tts_options else 0,
    )

    if ("groq" in (st.session_state.stt_mode, st.session_state.llm_mode, st.session_state.tts_mode)
            and not groq_key_configured()):
        st.warning("GROQ_API_KEY is not set in `.env` — the Groq engine(s) you selected will fail. Add the key, or switch back to the local engine.")

    st.session_state.retrieval_k = st.slider("Chunks retrieved (k)", min_value=1, max_value=10, value=st.session_state.retrieval_k)
    st.session_state.show_sources = st.toggle("Show retrieved sources", value=st.session_state.show_sources)

    with st.expander("Configuration (read-only)"):
        st.write(f"Embedding model: `{config.EMBEDDING_MODEL}`")
        st.write(f"Data dir: `{config.DATA_DIR}`")
        st.write(f"Vector store dir: `{config.VECTORSTORE_DIR}`")


# ============================================================================
# Main chat area
# ============================================================================
st.markdown(
    "<h1 style='text-align:center;'>🎙️ Audio & Speech Conversational Assistant</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<h4 style='text-align:center; color:#10a37f;'>Ask by typing or speaking — every answer comes back as text and speech</h4>",
    unsafe_allow_html=True,
)

# ---- render chat history ----
for msg in st.session_state.messages:
    if msg["role"] == "user":
        with st.chat_message("user", avatar="🧑"):
            mode_badge = "🎤 Voice" if msg.get("input_mode") == "audio" else "⌨️ Text"
            st.markdown(f'<span class="badge badge-blue">{mode_badge}</span>', unsafe_allow_html=True)
            st.markdown(msg["content"])
    else:
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(msg["content"])

            badge = (
                '<span class="badge badge-green">● grounded in sources</span>'
                if msg.get("sources")
                else '<span class="badge badge-amber">● no matching sources</span>'
            )
            st.markdown(badge, unsafe_allow_html=True)

            if msg.get("audio_path") and os.path.exists(msg["audio_path"]):
                st.audio(msg["audio_path"])
            elif msg.get("tts_error"):
                st.warning(
                    f"🔇 Text answer only — audio synthesis failed "
                    f"(engine: `{st.session_state.tts_mode}`): {msg['tts_error']}"
                )

            if st.session_state.show_sources and msg.get("sources"):
                with st.expander(f"📎 Sources ({len(msg['sources'])})"):
                    for i, s in enumerate(msg["sources"], start=1):
                        st.markdown(f'<div class="source-box"><b>{i}.</b> {s}</div>', unsafe_allow_html=True)

if not st.session_state.messages:
    st.info("👋 Ask a question by typing below, or use voice input to speak your question. You'll get an answer in both text and audio.")

st.divider()

# ---- voice input ----
with st.expander("🎙️ Ask by voice", expanded=False):
    _vcol1, _vcol2 = st.columns(2)

    with _vcol1:
        st.markdown("**Record a question**")
        if _HAS_MIC_RECORDER:
            _rec_bytes = audio_recorder(
                text="Click to record",
                icon_size="2x",
                pause_threshold=2.0,
                sample_rate=16000,
                key="voice_recorder",
            )
            if _rec_bytes:
                _rec_hash = hashlib.md5(_rec_bytes).hexdigest()
                if _rec_hash != st.session_state.get("_last_recorded_hash"):
                    st.session_state._last_recorded_hash = _rec_hash
                    handle_audio_query(_rec_bytes, suffix=".wav")
        else:
            st.caption("Install `audio-recorder-streamlit` to enable live mic recording.")

    with _vcol2:
        st.markdown("**...or upload an audio file**")
        _uploaded_audio = st.file_uploader(
            "Upload audio question",
            type=ALLOWED_AUDIO_EXTENSIONS,
            key="audio_query_uploader",
            label_visibility="collapsed",
        )
        if _uploaded_audio is not None:
            _audio_bytes = _uploaded_audio.getvalue()
            _up_hash = hashlib.md5(_audio_bytes).hexdigest()
            if _up_hash != st.session_state.get("_last_uploaded_audio_hash"):
                st.session_state._last_uploaded_audio_hash = _up_hash
                _suffix = os.path.splitext(_uploaded_audio.name)[1] or ".wav"
                handle_audio_query(_audio_bytes, suffix=_suffix)

# ---- text input (always docked at the bottom) ----
_prompt = st.chat_input("Type your question here ... 💬")
if _prompt:
    handle_query(_prompt, input_mode="text")
    