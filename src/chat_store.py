import json
import os
import uuid
from datetime import datetime

CHAT_DIR = "chat_history"


def _ensure_dir() -> None:
    os.makedirs(CHAT_DIR, exist_ok=True)


def _chat_path(chat_id: str) -> str:
    return os.path.join(CHAT_DIR, f"{chat_id}.json")


def list_chats() -> list:
    """Return chat summaries (id, title, updated_at), most recently updated first."""
    _ensure_dir()
    chats = []
    for fname in os.listdir(CHAT_DIR):
        if not fname.endswith(".json"):
            continue
        try:
            with open(os.path.join(CHAT_DIR, fname), "r", encoding="utf-8") as f:
                data = json.load(f)
            chats.append({
                "id": data["id"],
                "title": data.get("title", "Untitled Chat"),
                "updated_at": data.get("updated_at", ""),
            })
        except (json.JSONDecodeError, KeyError, OSError):
            continue
    chats.sort(key=lambda c: c["updated_at"], reverse=True)
    return chats


def create_chat(title: str = "New Chat") -> str:
    _ensure_dir()
    chat_id = uuid.uuid4().hex[:12]
    now = datetime.now().isoformat()
    data = {
        "id": chat_id,
        "title": title,
        "created_at": now,
        "updated_at": now,
        "messages": [],
    }
    with open(_chat_path(chat_id), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return chat_id


def load_chat(chat_id: str) -> dict:
    path = _chat_path(chat_id)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Chat not found: {chat_id}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_chat(chat_id: str, title: str, messages: list) -> None:
    _ensure_dir()
    created_at = datetime.now().isoformat()
    if os.path.exists(_chat_path(chat_id)):
        created_at = load_chat(chat_id).get("created_at", created_at)

    data = {
        "id": chat_id,
        "title": title,
        "created_at": created_at,
        "updated_at": datetime.now().isoformat(),
        "messages": messages,
    }
    with open(_chat_path(chat_id), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def rename_chat(chat_id: str, new_title: str) -> None:
    data = load_chat(chat_id)
    data["title"] = new_title
    data["updated_at"] = datetime.now().isoformat()
    with open(_chat_path(chat_id), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def delete_chat(chat_id: str) -> None:
    path = _chat_path(chat_id)
    if os.path.exists(path):
        os.remove(path)