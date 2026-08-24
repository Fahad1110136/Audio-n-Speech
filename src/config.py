import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"
from dotenv import load_dotenv
load_dotenv()

# --- Groq ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# --- Mode switches ---
# STT_MODE = os.getenv("STT_MODE", "groq")
# TTS_MODE = os.getenv("TTS_MODE", "groq")
# LLM_MODE = os.getenv("LLM_MODE", "groq")

STT_MODE = os.getenv("STT_MODE", "whisperx")
TTS_MODE = os.getenv("TTS_MODE", "piper")
LLM_MODE = os.getenv("LLM_MODE", "ollama")

# --- Groq model names ---
GROQ_STT_MODEL = os.getenv("GROQ_STT_MODEL", "whisper-large-v3-turbo")
GROQ_LLM_MODEL = os.getenv("GROQ_LLM_MODEL", "llama-3.3-70b-versatile")
GROQ_TTS_MODEL = os.getenv("GROQ_TTS_MODEL", "canopylabs/orpheus-v1-english")
GROQ_TTS_VOICE = os.getenv("GROQ_TTS_VOICE", "troy")

# --- Local STT (WhisperX) ---
WHISPERX_MODEL_SIZE = os.getenv("WHISPERX_MODEL_SIZE", "small")      # tiny/base/small/medium/large-v2/large-v3
WHISPERX_DEVICE = os.getenv("WHISPERX_DEVICE", "cpu")                # "cpu" or "cuda"
WHISPERX_COMPUTE_TYPE = os.getenv("WHISPERX_COMPUTE_TYPE", "int8")   # "int8" on cpu, "float16" on cuda
WHISPERX_LANGUAGE = os.getenv("WHISPERX_LANGUAGE", "en")
WHISPERX_BATCH_SIZE = int(os.getenv("WHISPERX_BATCH_SIZE", "8"))

# --- Local LLM (Ollama - efficient light model) ---
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")

# --- Local TTS (Piper) ---
PIPER_EXECUTABLE = os.getenv("PIPER_EXECUTABLE", "piper")           # path to piper binary, or just "piper" if on PATH
PIPER_MODEL_PATH = os.getenv("PIPER_MODEL_PATH", "models/en_US-lessac-medium.onnx")
PIPER_LENGTH_SCALE = os.getenv("PIPER_LENGTH_SCALE", "1.0")         # >1.0 slower, <1.0 faster

# --- Embeddings ---
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# --- Paths ---
DATA_DIR = os.getenv("DATA_DIR", "data")
VECTORSTORE_DIR = os.getenv("VECTORSTORE_DIR", "vectorstore")

if GROQ_API_KEY is None and "groq" in (STT_MODE, TTS_MODE, LLM_MODE):
    raise EnvironmentError(
        "GROQ_API_KEY not found but STT_MODE/TTS_MODE/LLM_MODE is set to 'groq'. "
        "Either copy .env.example to .env and fill in your key, or switch that "
        "mode to its local equivalent (whisperx / ollama)."
    )