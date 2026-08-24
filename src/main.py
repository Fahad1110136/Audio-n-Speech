import argparse
import os
from src import stt, tts, rag

EXIT_WORDS = {"exit", "quit", "bye"}

def get_query_text(args) -> str:
    if args.audio:
        print(f"Transcribing {args.audio} ...")
        text = stt.transcribe_audio(args.audio)
        print(f"Transcript: {text}")
        return text
    elif args.text:
        return args.text
    else:
        raise ValueError("Provide either --text or --audio as the query input !")

def answer_query(query_text: str, args) -> None:
    # Run one query through RAG (+ optional TTS) and print the result."""
    print("Retrieving context and Generating answer ...")
    result = rag.rag_answer(query_text)

    print("\n--- Answer ---")
    print(result["answer"])
    print("\n--- Sources ---")
    for src in result["sources"]:
        print(f"- {src}")

    if not args.no_speak:
        path = tts.synthesize_speech(result["answer"], output_path=args.out)
        print(f"\nSpoken answer saved to: {path}")


def run_interactive_loop(args) -> None:
    # Keep asking for text questions until the user exits
    print('\nChatbot Ready! — Type your Question, or enter exit/quit/bye to Exit Chat.')
    while True:
        try:
            query_text = input("\nYou: ").strip()
        except KeyboardInterrupt:
            print("\nExiting ... Goodbye !")
            break

        if not query_text:
            continue

        if query_text.lower() in EXIT_WORDS:
            print("Exiting ... Goodbye !")
            break

        try:
            answer_query(query_text, args)
        except Exception as e:
            # Don't let one bad query crash the whole session.
            print(f"\n[Error] {e}\nTry again, or type 'exit' to leave.")


def main():
    parser = argparse.ArgumentParser(description="Audio RAG pipeline (Groq-only phase)")
    parser.add_argument("--text", type=str, help="Text query (one-shot)")
    parser.add_argument("--audio", type=str, help="Path to an audio file containing the query (one-shot)")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the vector store from data/")
    parser.add_argument("--no-speak", action="store_true", help="Skip generating spoken audio output")
    parser.add_argument("--out", type=str, default="output_audio/answer.wav", help="Path for the spoken answer")
    args = parser.parse_args()

    if args.rebuild:
        rag.build_vectorstore()

    if args.text or args.audio:
        # Existing one-shot behavior — unchanged.
        query_text = get_query_text(args)
        answer_query(query_text, args)
        return

    if args.rebuild:
        # Only asked to rebuild -> don't force them into the loop.
        return
    # No --text/--audio/--rebuild given -> interactive loop mode.
    run_interactive_loop(args)

if __name__ == "__main__":
    main()








# import argparse
# import os
# from src import stt, tts, rag

# def get_query_text(args) -> str:
#     if args.audio:
#         print(f"Transcribing {args.audio} ...")
#         text = stt.transcribe_audio(args.audio)
#         print(f"Transcript: {text}")
#         return text
#     elif args.text:
#         return args.text
#     else:
#         raise ValueError("Provide either --text or --audio as the query input !")


# def main():
#     parser = argparse.ArgumentParser(description="Audio/Speech RAG pipeline")
#     parser.add_argument("--text", type=str, help="Text query")
#     parser.add_argument("--audio", type=str, help="Path to an audio file containing the query")
#     parser.add_argument("--rebuild", action="store_true", help="Rebuild the vector store from data/")
#     parser.add_argument("--no-speak", action="store_true", help="Skip generating spoken audio output")
#     parser.add_argument("--out", type=str, default="output_audio/answer.wav", help="Path for the spoken answer")
#     args = parser.parse_args()

#     if args.rebuild:
#         rag.build_vectorstore()

#     if not args.text and not args.audio:
#         print("Nothing to do — pass --text, --audio, or --rebuild. Use -h for help.")
#         return

#     query_text = get_query_text(args)

#     print("Retrieving context and Generating answer...")
#     result = rag.rag_answer(query_text)

#     print("\n--- Answer ---")
#     print(result["answer"])
#     print("\n--- Sources ---")
#     for src in result["sources"]:
#         print(f"- {src}")

#     if not args.no_speak:
#         path = tts.synthesize_speech(result["answer"], output_path=args.out)
#         print(f"\nSpoken answer saved to: {path}")

# if __name__ == "__main__":
#     main()