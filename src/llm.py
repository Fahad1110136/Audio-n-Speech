import requests
from groq import Groq
from src import config

_client = Groq(api_key=config.GROQ_API_KEY) if config.GROQ_API_KEY else None

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, concise assistant. Answer only using the provided "
    "context when context is given. If the answer isn't in the context, say so."
)


def _generate_groq(prompt, system_prompt, model, temperature, max_tokens) -> str:
    if _client is None:
        raise EnvironmentError("GROQ_API_KEY not set but LLM_MODE is 'groq'.")

    completion = _client.chat.completions.create(
        model=model or config.GROQ_LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return completion.choices[0].message.content


def _generate_ollama(prompt, system_prompt, model, temperature, max_tokens) -> str:
    response = requests.post(
        f"{config.OLLAMA_BASE_URL}/api/chat",
        json={
            "model": model or config.OLLAMA_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        },
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["message"]["content"]


def generate_response(
    prompt: str,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    model: str = None,
    temperature: float = 0.3,
    max_tokens: int = 1024,
    mode: str = None,
) -> str:
    """mode overrides config.LLM_MODE for this single call (used by the Streamlit UI's
    model switcher). Leave as None to use whatever is set in .env."""
    active_mode = mode or config.LLM_MODE

    if active_mode == "ollama":
        return _generate_ollama(prompt, system_prompt, model, temperature, max_tokens)
    else:
        return _generate_groq(prompt, system_prompt, model, temperature, max_tokens)








# #  @@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@ Local Version @@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
# import requests
# from groq import Groq
# from src import config

# _client = Groq(api_key=config.GROQ_API_KEY) if config.GROQ_API_KEY else None

# DEFAULT_SYSTEM_PROMPT = (
#     "You are a helpful, concise assistant. Answer only using the provided "
#     "context when context is given. If the answer isn't in the context, say so."
# )


# def _generate_groq(prompt, system_prompt, model, temperature, max_tokens) -> str:
#     if _client is None:
#         raise EnvironmentError("GROQ_API_KEY not set but LLM_MODE is 'groq'.")

#     completion = _client.chat.completions.create(
#         model=model or config.GROQ_LLM_MODEL,
#         messages=[
#             {"role": "system", "content": system_prompt},
#             {"role": "user", "content": prompt},
#         ],
#         temperature=temperature,
#         max_tokens=max_tokens,
#     )
#     return completion.choices[0].message.content


# def _generate_ollama(prompt, system_prompt, model, temperature, max_tokens) -> str:
#     response = requests.post(
#         f"{config.OLLAMA_BASE_URL}/api/chat",
#         json={
#             "model": model or config.OLLAMA_MODEL,
#             "messages": [
#                 {"role": "system", "content": system_prompt},
#                 {"role": "user", "content": prompt},
#             ],
#             "stream": False,
#             "options": {
#                 "temperature": temperature,
#                 "num_predict": max_tokens,
#             },
#         },
#         timeout=120,
#     )
#     response.raise_for_status()
#     return response.json()["message"]["content"]


# def generate_response(
#     prompt: str,
#     system_prompt: str = DEFAULT_SYSTEM_PROMPT,
#     model: str = None,
#     temperature: float = 0.3,
#     max_tokens: int = 1024,
# ) -> str:

#     if config.LLM_MODE == "ollama":
#         return _generate_ollama(prompt, system_prompt, model, temperature, max_tokens)
#     else:
#         return _generate_groq(prompt, system_prompt, model, temperature, max_tokens)








# @@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@ Groq Version @@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
# from groq import Groq
# from src import config

# _client = Groq(api_key=config.GROQ_API_KEY)

# DEFAULT_SYSTEM_PROMPT = (
#     "You are a helpful, concise assistant. Answer only using the provided "
#     "context when context is given. If the answer isn't in the context, say so."
# )

# def generate_response(
#     prompt: str,
#     system_prompt: str = DEFAULT_SYSTEM_PROMPT,
#     model: str = None,
#     temperature: float = 0.3,
#     max_tokens: int = 1024,
# ) -> str:

#     completion = _client.chat.completions.create(
#         model=model or config.GROQ_LLM_MODEL,
#         messages=[
#             {"role": "system", "content": system_prompt},
#             {"role": "user", "content": prompt},
#         ],
#         temperature=temperature,
#         max_tokens=max_tokens,
#     )
#     return completion.choices[0].message.content