# 🎙️ Audio & Speech Conversational RAG Assistant

A Retrieval-Augmented Generation (RAG) chatbot that answers questions about your
own documents (`.pdf`, `.txt`, `.md`) — asked either by **typing** or by
**speaking** — and always replies back in **both text and speech**.

It runs two ways:
- **CLI** (`src/main.py`) — one-shot or interactive terminal chat.
- **Web UI** (`app.py`) — a Streamlit app with chat history, document
  upload/indexing, voice recording/upload, and an engine switcher.

---

## ✨ Features

- **Text or voice questions** — type a question, upload an audio file, or
  record your voice from the browser mic.
- **Text + audio answers** — every response is generated as text *and*
  synthesized to speech automatically.
- **RAG over your own documents** — upload `.pdf` / `.txt` / `.md` files,
  build a local Chroma vector store, and get answers grounded in your
  content (with source citations).
- **Swappable engines** — switch between local and hosted engines per
  component, no code changes required:
  | Component | Local (default) | Hosted |
  |---|---|---|
  | STT | WhisperX | Groq (`whisper-large-v3-turbo`) |
  | LLM | Ollama (`qwen2.5:7b`) | Groq (`llama-3.3-70b-versatile`) |
  | TTS | Piper | Groq (`orpheus-v1-english`) |
- **Persistent chat history** — multiple chats, rename/delete, saved to disk.

---

## 📁 Project Structure

```
app.py                
src/
  main.py                           
  config.py                         
  rag.py                            
  llm.py                            
  stt.py                            
  tts.py                            
  chat_store.py                     
models/                             
data/                                
vectorstore/                         
chat_history/                        
output_audio/                        
temp_audio/                          
requirements.txt
.streamlit/config.toml               
```

---

## ⚙️ Setup

1. **Create a virtual environment and install dependencies**
   ```bash
   python -m venv venv
   source venv/bin/activate        # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Configure environment variables** — create a `.env` file in the project
   root:
   ```env
   # Only required if you use any "groq" engine mode
   GROQ_API_KEY=your_groq_api_key_here

   # Engine selection (defaults shown)
   STT_MODE=whisperx      # whisperx | groq
   LLM_MODE=ollama        # ollama | groq
   TTS_MODE=piper         # piper | groq
   ```

3. **Local engine prerequisites** (only needed for the local defaults):
   - **Ollama** — install from [ollama.com](https://ollama.com), then
     `ollama pull qwen2.5:7b` (or set `OLLAMA_MODEL` to a model you have).
   - **Piper** — install the `piper` executable and make sure
     `models/en_US-lessac-medium.onnx` (already included) is available, or
     point `PIPER_MODEL_PATH` to your own voice.
   - **WhisperX** — installed via `pip`; first run will download the model
     weights for `WHISPERX_MODEL_SIZE` (default `small`).

   To skip local setup entirely, set all three `*_MODE` vars to `groq` and
   just provide `GROQ_API_KEY`.

4. **Add your documents** to `data/` (or upload them from the web UI), then
   build the index:
   ```bash
   python -m src.main --rebuild
   ```

---

## ▶️ Running

### Web UI
```bash
streamlit run app.py
```
Then, in the sidebar: upload documents → **(Re)build Knowledge Base** →
ask a question by typing or by voice.

### CLI
```bash
# Interactive loop (speaks answers)
python -m src.main

# Interactive loop, text-only
python -m src.main --no-speak

# One-shot text question
python -m src.main --text "your question?"

# One-shot voice question, spoken answer
python -m src.main --audio "path/to/question.wav"

# One-shot voice question, text-only answer
python -m src.main --audio "path/to/question.wav" --no-speak

# Rebuild the vector store from data/
python -m src.main --rebuild
```

---

## 🧪 Utility scripts

- `check_audio_to_text_conversion.py <audio_path>` — quick manual STT test.
- `check_if_audio_empty.py` — inspects a `.wav` file's amplitude to confirm
  TTS output isn't silent.

---

## 📝 Notes

- `vectorstore/`, `chat_history/`, `output_audio/`, `temp_audio/`, `data/`,
  and `venv/` are generated/local and excluded from version control — see
  `.gitignore`.
- `GROQ_API_KEY` is only required if `STT_MODE`, `LLM_MODE`, or `TTS_MODE`
  is set to `groq`; the local defaults need no API key.