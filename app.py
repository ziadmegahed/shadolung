"""
Voice chat for the pronunciation agent.
Keep this file next to pronunciation_agent_openai.py.

Install:   pip install -U "streamlit>=1.52"  (plus the agent's libraries)
Run:       streamlit run chat_app.py
"""
import os
import tempfile

import streamlit as st

from shadowing import graph
from dotenv import load_dotenv

load_dotenv() 


def assess(audio_bytes: bytes, reference_bytes: bytes, reference_text: str) -> str:
    """Save both recordings to temporary files and run the agent on them."""
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "voice.wav")
        with open(path, "wb") as f:
            f.write(audio_bytes)
        reference_path = os.path.join(folder, "reference_audio")
        with open(reference_path, "wb") as f:
            f.write(reference_bytes)
        result = graph.invoke({"audio_path": path,
                               "reference_audio_path": reference_path,
                               "reference_text": reference_text})
    return result["feedback"]


def show(message: dict) -> None:
    with st.chat_message(message["role"]):
        if message.get("audio"):
            st.audio(message["audio"], format="audio/wav")
        if message.get("text"):
            st.markdown(message["text"])


st.title("Pronunciation Coach")
st.caption("Press the microphone, speak, then send. "
           "You can also type the sentence you are reading.")

with st.sidebar:
    st.header("Reference voice")
    uploaded = st.file_uploader("Upload it", type=["wav", "mp3", "m4a", "ogg"])
    recorded = st.audio_input("Or record it")
    source = uploaded or recorded
    reference = source.getvalue() if source else None
    if reference:
        st.audio(reference)

st.session_state.setdefault("messages", [])
for old_message in st.session_state.messages:
    show(old_message)

sent = st.chat_input("Record your voice", accept_audio=True)

if sent:
    audio = sent.audio.getvalue() if sent.audio else None
    user_message = {"role": "user", "audio": audio, "text": sent.text}
    st.session_state.messages.append(user_message)
    show(user_message)

    if audio is None:
        reply = "Please record your voice using the microphone button."
    elif reference is None:
        reply = "Please add a reference voice in the sidebar first."
    else:
        with st.spinner("Listening..."):
            try:
                reply = assess(audio, reference, sent.text)
            except Exception as error:
                reply = f"Something went wrong: {error}"

    bot_message = {"role": "assistant", "text": reply}
    st.session_state.messages.append(bot_message)
    show(bot_message)