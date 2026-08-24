## To Run, Interactive Loop:
python -m src.main (Text to Audio) |
python -m src.main --no-speak (Text to Text)

## To Build, Vector store when new documents added:
python -m src.main --rebuild

## Run RAG Pipelines
### To Run, as Text to Speech Chatbot:
python -m src.main  --text "your_Question_?"

### To Run, as Speech to Text Chatbot:
python -m src.main  --audio "path_to_the_audio" --no-speak

### To Run, as Speech to Speech Chatbot:
python -m src.main  --audio "path_to_the_audio"

### To Run, as Text to Text Chatbot:
python -m src.main  --audio "path_to_the_audio" --no-speak





