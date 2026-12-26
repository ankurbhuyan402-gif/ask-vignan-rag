import base64
import io
import json
import uuid
from datetime import datetime
from pathlib import Path

import ollama
import streamlit as st

MODEL = "hf.co/bartowski/Llama-3.2-3B-Instruct-uncensored-GGUF:Q4_K_M"
VISION_MODEL = "qwen3.5:4b"  # used for photos; your Llama model reads text only
MAX_FILE_CHARS = 12000  # longer files are cut so they fit in memory
IMAGE_TYPES = ["png", "jpg", "jpeg"]
FILE_TYPES = ["pdf", "docx", "txt", "md", "csv", "json", "py"]
HISTORY_FILE = Path(__file__).with_name("chats.json")

st.set_page_config(page_title="Ankur assistant", page_icon="💬", layout="centered")


def load_chats():
    if not HISTORY_FILE.exists():
        return {}
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        st.error(f"Could not read {HISTORY_FILE.name}. Move or fix that file, then reload.")
        st.stop()  # stop here so the old history is not overwritten


def save_chats():
    temp = HISTORY_FILE.with_suffix(".tmp")
    temp.write_text(json.dumps(st.session_state.chats, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(HISTORY_FILE)


if "chats" not in st.session_state:
    st.session_state.chats = load_chats()
    st.session_state.current = None  # None means a new, unsaved chat

chats = st.session_state.chats


def read_file(file):
    name = file.name.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader
        pages = PdfReader(io.BytesIO(file.getvalue())).pages
        return "\n".join(page.extract_text() or "" for page in pages)
    if name.endswith(".docx"):
        from docx import Document
        return "\n".join(p.text for p in Document(io.BytesIO(file.getvalue())).paragraphs)
    return file.getvalue().decode("utf-8", errors="replace")


def build_message(text, files):
    message = {"role": "user", "content": text, "files": [], "images": [], "file_text": ""}
    for file in files:
        message["files"].append(file.name)
        if file.name.lower().rsplit(".", 1)[-1] in IMAGE_TYPES:
            message["images"].append(base64.b64encode(file.getvalue()).decode())
            continue
        try:
            body = read_file(file).strip()
        except Exception as e:
            st.toast(f"Could not read {file.name}: {e}")
            body = ""
        if not body:
            st.toast(f"No text found in {file.name}")
        elif len(body) > MAX_FILE_CHARS:
            st.toast(f"{file.name} is long, so only the first part is used")
        message["file_text"] += f"\n\n--- File: {file.name} ---\n{body[:MAX_FILE_CHARS]}"
    return message


def show_message(message):
    with st.chat_message(message["role"]):
        for image in message.get("images", []):
            st.image(base64.b64decode(image), width=300)
        for name in message.get("files", []):
            st.caption(f"📎 {name}")
        st.markdown(message["content"])


def open_chat(chat_id):
    st.session_state.current = chat_id


def delete_chat(chat_id):
    chats.pop(chat_id, None)
    st.session_state.current = None
    save_chats()


def rename_chat(chat_id):
    title = st.session_state[f"title_{chat_id}"].strip()
    if title:
        chats[chat_id]["title"] = title
        save_chats()


with st.sidebar:
    st.button("➕ New chat", on_click=open_chat, args=(None,), use_container_width=True)
    search = st.text_input("Search chats", placeholder="Search chats", label_visibility="collapsed")

    st.caption("Your chats")
    newest_first = sorted(chats.items(), key=lambda item: item[1]["updated"], reverse=True)
    for chat_id, data in newest_first:
        text = data["title"] + " " + " ".join(m["content"] for m in data["messages"])
        if search.lower() in text.lower():
            st.button(
                data["title"], key=f"open_{chat_id}", on_click=open_chat, args=(chat_id,),
                type="primary" if chat_id == st.session_state.current else "secondary",
                use_container_width=True,
            )

    st.divider()
    current = st.session_state.current
    if current in chats:
        with st.expander("This chat"):
            st.text_input("Rename", chats[current]["title"], key=f"title_{current}",
                          on_change=rename_chat, args=(current,))
            transcript = "\n\n".join(f"{m['role']}: {m['content']}" for m in chats[current]["messages"])
            st.download_button("Download", transcript, "chat.txt", use_container_width=True)
            st.button("Delete", on_click=delete_chat, args=(current,), use_container_width=True)

    with st.expander("Settings"):
        model = st.text_input("Ollama model", MODEL)
        system_prompt = st.text_area("How should it behave?", "You are a helpful assistant.")
        temperature = st.slider("Creativity", 0.0, 1.5, 0.7, 0.1)

st.title("Ankur assistant")

messages = chats[current]["messages"] if current in chats else []
if not messages:
    st.caption("How can I help you today?")

for message in messages:
    show_message(message)


def stream_reply():
    request = []
    for m in messages[-20:]:
        item = {"role": m["role"], "content": m["content"] + m.get("file_text", "")}
        if m.get("images"):
            item["images"] = m["images"]
        request.append(item)
    has_photo = any("images" in item for item in request)
    extra = {"think": False} if has_photo else {}  # thinking delays the answer
    for chunk in ollama.chat(
        **extra,
        model=VISION_MODEL if has_photo else model,
        messages=[{"role": "system", "content": system_prompt}] + request,
        stream=True,
        options={"temperature": temperature, "num_ctx": 8192},
    ):
        yield chunk["message"]["content"]


def answer():
    with st.chat_message("assistant"):
        try:
            with st.spinner("Working on it... the first reply can take a while"):
                reply = st.write_stream(stream_reply())
        except Exception as e:
            st.error(f"No reply from Ollama. Check that it is running. Details: {e}")
            return
        if not reply:
            st.error("The model returned an empty reply. Press Regenerate, or start a new chat.")
            return
    messages.append({"role": "assistant", "content": reply})
    chats[st.session_state.current]["updated"] = datetime.now().isoformat()
    save_chats()
    st.rerun()


prompt = st.chat_input("Message Ankur assistant", accept_file="multiple",
                       file_type=IMAGE_TYPES + FILE_TYPES)
if prompt:
    message = build_message(prompt.text, prompt.files)
    if current not in chats:
        current = st.session_state.current = uuid.uuid4().hex
        title = prompt.text or message["files"][0]
        chats[current] = {"title": title[:35], "messages": [], "updated": ""}
    messages = chats[current]["messages"]
    messages.append(message)
    chats[current]["updated"] = datetime.now().isoformat()
    save_chats()  # keep the question even if the reply fails
    show_message(message)
    answer()
elif messages and st.button("🔄 Regenerate"):
    if messages[-1]["role"] == "assistant":
        messages.pop()
    answer()