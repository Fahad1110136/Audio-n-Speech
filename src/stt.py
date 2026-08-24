import os
from groq import Groq
from src import config

_client = Groq(api_key=config.GROQ_API_KEY) if config.GROQ_API_KEY else None

# --- lazy-loaded WhisperX model (loaded once, reused across calls) ---
_whisperx_model = None


def _get_whisperx_model():
    global _whisperx_model
    if _whisperx_model is None:
        import whisperx
        _whisperx_model = whisperx.load_model(
            config.WHISPERX_MODEL_SIZE,
            config.WHISPERX_DEVICE,
            compute_type=config.WHISPERX_COMPUTE_TYPE,
        )
    return _whisperx_model


def _transcribe_groq(audio_file_path: str, language: str, prompt: str) -> str:
    if _client is None:
        raise EnvironmentError("GROQ_API_KEY not set but STT_MODE is 'groq'.")

    with open(audio_file_path, "rb") as f:
        transcription = _client.audio.transcriptions.create(
            file=(os.path.basename(audio_file_path), f.read()),
            model=config.GROQ_STT_MODEL,
            language=language,
            prompt=prompt,
            response_format="text",
            temperature=0.0,
        )

    return transcription if isinstance(transcription, str) else transcription.text


def _transcribe_whisperx(audio_file_path: str, language: str) -> str:
    import whisperx

    model = _get_whisperx_model()
    audio = whisperx.load_audio(audio_file_path)
    result = model.transcribe(
        audio,
        batch_size=config.WHISPERX_BATCH_SIZE,
        language=language or config.WHISPERX_LANGUAGE,
    )

    segments = result.get("segments", [])
    text = " ".join(seg["text"].strip() for seg in segments).strip()
    return text


def transcribe_audio(
    audio_file_path: str,
    language: str = "en",
    prompt: str = "",
    mode: str = None,
) -> str:
    """mode overrides config.STT_MODE for this single call (used by the Streamlit UI's
    model switcher). Leave as None to use whatever is set in .env."""
    if not os.path.exists(audio_file_path):
        raise FileNotFoundError(f"Audio file not found: {audio_file_path} !")

    active_mode = mode or config.STT_MODE

    if active_mode == "whisperx":
        return _transcribe_whisperx(audio_file_path, language)
    else:
        return _transcribe_groq(audio_file_path, language, prompt)








# # @@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@ Local Version @@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
# import os
# from groq import Groq
# from src import config

# _client = Groq(api_key=config.GROQ_API_KEY) if config.GROQ_API_KEY else None

# # --- lazy-loaded WhisperX model (loaded once, reused across calls) ---
# _whisperx_model = None
# _whisperx_align_model = None
# _whisperx_align_metadata = None


# def _get_whisperx_model():
#     global _whisperx_model
#     if _whisperx_model is None:
#         import whisperx
#         _whisperx_model = whisperx.load_model(
#             config.WHISPERX_MODEL_SIZE,
#             config.WHISPERX_DEVICE,
#             compute_type=config.WHISPERX_COMPUTE_TYPE,
#         )
#     return _whisperx_model


# def _transcribe_groq(audio_file_path: str, language: str, prompt: str) -> str:
#     if _client is None:
#         raise EnvironmentError("GROQ_API_KEY not set but STT_MODE is 'groq'.")

#     with open(audio_file_path, "rb") as f:
#         transcription = _client.audio.transcriptions.create(
#             file=(os.path.basename(audio_file_path), f.read()),
#             model=config.GROQ_STT_MODEL,
#             language=language,
#             prompt=prompt,
#             response_format="text",
#             temperature=0.0,
#         )

#     # response_format="text" -> the SDK returns a plain string
#     return transcription if isinstance(transcription, str) else transcription.text


# def _transcribe_whisperx(audio_file_path: str, language: str) -> str:
#     import whisperx

#     model = _get_whisperx_model()
#     audio = whisperx.load_audio(audio_file_path)
#     result = model.transcribe(
#         audio,
#         batch_size=config.WHISPERX_BATCH_SIZE,
#         language=language or config.WHISPERX_LANGUAGE,
#     )

#     segments = result.get("segments", [])
#     text = " ".join(seg["text"].strip() for seg in segments).strip()
#     return text


# def transcribe_audio(audio_file_path: str, language: str = "en", prompt: str = "") -> str:
#     if not os.path.exists(audio_file_path):
#         raise FileNotFoundError(f"Audio file not found: {audio_file_path} !")

#     if config.STT_MODE == "whisperx":
#         return _transcribe_whisperx(audio_file_path, language)
#     else:
#         return _transcribe_groq(audio_file_path, language, prompt)







# @@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@ Groq Version @@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
# import os
# from groq import Groq
# from src import config

# _client = Groq(api_key=config.GROQ_API_KEY)

# def transcribe_audio(audio_file_path: str, language: str = "en", prompt: str = "") -> str:
#     if not os.path.exists(audio_file_path):
#         raise FileNotFoundError(f"Audio file not found: {audio_file_path} !")

#     with open(audio_file_path, "rb") as f:
#         transcription = _client.audio.transcriptions.create(
#             file=(os.path.basename(audio_file_path), f.read()),
#             model=config.GROQ_STT_MODEL,
#             language=language,
#             prompt=prompt,
#             response_format="text",
#             temperature=0.0,
#         )

#     # response_format="text" -> the SDK returns a plain string
#     return transcription if isinstance(transcription, str) else transcription.text