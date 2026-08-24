import os
import subprocess
from groq import Groq
from src import config

_client = Groq(api_key=config.GROQ_API_KEY) if config.GROQ_API_KEY else None

# Groq TTS has a hard input length limit; keep requests comfortably under it.
_MAX_CHARS = 2000


def _synthesize_groq(text: str, output_path: str, voice: str, response_format: str) -> str:
    if _client is None:
        raise EnvironmentError("GROQ_API_KEY not set but TTS_MODE is 'groq'.")

    if len(text) > _MAX_CHARS:
        raise ValueError(
            f"Text too long ({len(text)} chars) ... Split into chunks under {_MAX_CHARS} chars !"
        )

    response = _client.audio.speech.create(
        model=config.GROQ_TTS_MODEL,
        voice=voice or config.GROQ_TTS_VOICE,
        input=text.strip(),
        response_format=response_format,
    )

    audio_bytes = response.read()
    with open(output_path, "wb") as f:
        f.write(audio_bytes)

    return output_path


def _synthesize_piper(text: str, output_path: str) -> str:
    if not os.path.exists(config.PIPER_MODEL_PATH):
        raise FileNotFoundError(
            f"Piper voice model not found: {config.PIPER_MODEL_PATH} ... "
            "Set PIPER_MODEL_PATH in .env to a downloaded .onnx voice file."
        )

    cmd = [
        config.PIPER_EXECUTABLE,
        "--model", config.PIPER_MODEL_PATH,
        "--length_scale", str(config.PIPER_LENGTH_SCALE),
        "--output_file", output_path,
    ]

    result = subprocess.run(
        cmd,
        input=text.strip().encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    if result.returncode != 0:
        raise RuntimeError(f"Piper failed: {result.stderr.decode('utf-8', errors='ignore')}")

    return output_path


def synthesize_speech(
    text: str,
    output_path: str = "output_audio/speech.wav",
    voice: str = None,
    response_format: str = "wav",
    mode: str = None,
) -> str:
    """mode overrides config.TTS_MODE for this single call (used by the Streamlit UI's
    model switcher). Leave as None to use whatever is set in .env."""
    if not text or not text.strip():
        raise ValueError("Text to synthesize cannot be empty !")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    active_mode = mode or config.TTS_MODE

    if active_mode == "piper":
        return _synthesize_piper(text, output_path)
    else:
        return _synthesize_groq(text, output_path, voice, response_format)








# # @@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@ Local Version @@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
# import os
# import subprocess
# from groq import Groq
# from src import config

# _client = Groq(api_key=config.GROQ_API_KEY) if config.GROQ_API_KEY else None

# # Groq TTS has a hard input length limit; keep requests comfortably under it.
# _MAX_CHARS = 2000


# def _synthesize_groq(text: str, output_path: str, voice: str, response_format: str) -> str:
#     if _client is None:
#         raise EnvironmentError("GROQ_API_KEY not set but TTS_MODE is 'groq'.")

#     if len(text) > _MAX_CHARS:
#         raise ValueError(
#             f"Text too long ({len(text)} chars) ... Split into chunks under {_MAX_CHARS} chars !"
#         )

#     response = _client.audio.speech.create(
#         model=config.GROQ_TTS_MODEL,
#         voice=voice or config.GROQ_TTS_VOICE,
#         input=text.strip(),
#         response_format=response_format,
#     )

#     audio_bytes = response.read()
#     with open(output_path, "wb") as f:
#         f.write(audio_bytes)

#     return output_path


# def _synthesize_piper(text: str, output_path: str) -> str:
#     if not os.path.exists(config.PIPER_MODEL_PATH):
#         raise FileNotFoundError(
#             f"Piper voice model not found: {config.PIPER_MODEL_PATH} ... "
#             "Set PIPER_MODEL_PATH in .env to a downloaded .onnx voice file."
#         )

#     cmd = [
#         config.PIPER_EXECUTABLE,
#         "--model", config.PIPER_MODEL_PATH,
#         "--length_scale", str(config.PIPER_LENGTH_SCALE),
#         "--output_file", output_path,
#     ]

#     result = subprocess.run(
#         cmd,
#         input=text.strip().encode("utf-8"),
#         stdout=subprocess.PIPE,
#         stderr=subprocess.PIPE,
#     )

#     if result.returncode != 0:
#         raise RuntimeError(f"Piper failed: {result.stderr.decode('utf-8', errors='ignore')}")

#     return output_path


# def synthesize_speech(
#     text: str,
#     output_path: str = "output_audio/speech.wav",
#     voice: str = None,
#     response_format: str = "wav",
# ) -> str:

#     if not text or not text.strip():
#         raise ValueError("Text to synthesize cannot be empty !")

#     os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

#     if config.TTS_MODE == "piper":
#         return _synthesize_piper(text, output_path)
#     else:
#         return _synthesize_groq(text, output_path, voice, response_format)







# # @@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@ Groq Version @@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
# import os
# from groq import Groq
# from src import config

# _client = Groq(api_key=config.GROQ_API_KEY)

# # Groq TTS has a hard input length limit; keep requests comfortably under it.
# _MAX_CHARS = 2000

# def synthesize_speech(
#     text: str,
#     output_path: str = "output_audio/speech.wav",
#     voice: str = None,
#     response_format: str = "wav",
# ) -> str:

#     if not text or not text.strip():
#         raise ValueError("Text to synthesize cannot be empty !")

#     if len(text) > _MAX_CHARS:
#         raise ValueError(
#             f"Text too long ({len(text)} chars) ... Split into chunks under {_MAX_CHARS} chars !"
#         )

#     os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

#     response = _client.audio.speech.create(
#         model=config.GROQ_TTS_MODEL,
#         voice=voice or config.GROQ_TTS_VOICE,
#         input=text.strip(),
#         response_format=response_format,
#     )
    
#     audio_bytes = response.read()  # or response.content depending on SDK version
#     # print("Bytes received:", len(audio_bytes))
#     with open(output_path, "wb") as f:
#         f.write(audio_bytes)
    
#     response.write_to_file(output_path)
#     return output_path