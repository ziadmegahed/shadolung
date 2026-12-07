"""
LangGraph agent that compares your pronunciation with a reference voice.

Install:   pip install -U langgraph langchain-openai librosa soundfile numpy
           (ffmpeg must be on PATH)
Key:       set the OPENAI_API_KEY environment variable
Run:       python pronunciation_agent_openai.py my_voice.m4a reference.mp3
"""
import base64
import io
import subprocess
import sys
from typing import TypedDict

import librosa
import numpy as np
import soundfile as sf
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph


MODEL = "gpt-audio-1.5"
SR = 16000
HOP = 256

SYSTEM_PROMPT = """
You are a friendly American English pronunciation coach.
You get a REFERENCE recording (the model to imitate), a LEARNER recording, and
measurements computed from both. Compare the learner with the reference.
Explain in short, simple American English. Write readable Markdown, never JSON.

Use exactly this layout:

## Overall score: <number>/100
<one sentence: the main strength and the first thing to work on>

## Scores
| Area | Score /100 | Compared with the reference |
Rows, in this order: Phoneme accuracy, Phoneme duration, Stress, Intonation,
Rhythm, Fluency, Accent similarity.

## What I heard
<the learner's words as they actually sounded>

## Fix these first
At most 5 items. For each: the word, **You said** and **Reference said**
(easy spelling and IPA), which area it affects, and **How** to fix it.

## Practice
<3 short steps or sentences that target the weakest areas>

Rules:
- Use the measurements as evidence for duration, rhythm, fluency and intonation.
- A higher or deeper voice is not a mistake. Judge sounds and patterns only.
- Report only differences you actually hear. Scores are estimates.
- If the two recordings say different words, say so and give no scores.
- If either recording has no clear speech, say so and give no scores.
"""


class State(TypedDict, total=False):
    audio_path: str            # your recording
    reference_audio_path: str  # the voice to imitate
    reference_text: str        # optional: the sentence being read
    audio: bytes
    reference_audio: bytes
    measurements: str
    feedback: str


def to_wav(path: str) -> bytes:
    """Convert any recording to 16 kHz mono WAV, kept in memory."""
    return subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", path,
         "-ar", str(SR), "-ac", "1", "-f", "wav", "pipe:1"],
        check=True, capture_output=True,
    ).stdout


def convert_audio(state: State) -> State:
    return {
        "audio": to_wav(state["audio_path"]),
        "reference_audio": to_wav(state["reference_audio_path"]),
    }


def analyze(wav: bytes) -> dict:
    """Timing, pauses and pitch of one recording."""
    y, _ = sf.read(io.BytesIO(wav), dtype="float32")
    parts = librosa.effects.split(y, top_db=35, hop_length=HOP)
    if len(parts) == 0:
        raise ValueError("A recording is silent. Please record again.")
    gaps = [(b[0] - a[1]) / SR for a, b in zip(parts, parts[1:])]
    pauses = [g for g in gaps if g >= 0.25]
    y = y[parts[0][0]:parts[-1][1]]  # cut silence at both ends

    f0, _, _ = librosa.pyin(y, fmin=65, fmax=500, sr=SR,
                            frame_length=1024, hop_length=HOP)
    voiced = f0[~np.isnan(f0)]
    # semitones around the speaker's own median, so deep and high voices compare
    pitch = 12 * np.log2(f0 / np.median(voiced)) if len(voiced) else f0
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=13, hop_length=HOP)[1:]
    return {
        "duration": len(y) / SR,
        "pauses": len(pauses),
        "pause_time": sum(pauses),
        "pitch": pitch,
        "mfcc": mfcc,
    }


def pitch_range(pitch: np.ndarray) -> float:
    voiced = pitch[~np.isnan(pitch)]
    return float(np.ptp(np.percentile(voiced, [5, 95]))) if len(voiced) else 0.0


def measure_audio(state: State) -> State:
    """Numbers that compare the two recordings."""
    ref, me = analyze(state["reference_audio"]), analyze(state["audio"])

    # line up the same sounds in time, then compare the pitch at those points
    _, path = librosa.sequence.dtw(ref["mfcc"], me["mfcc"], metric="euclidean")
    n = min(len(ref["pitch"]), ref["mfcc"].shape[1])
    m = min(len(me["pitch"]), me["mfcc"].shape[1])
    diffs = [abs(ref["pitch"][i] - me["pitch"][j])
             for i, j in path if i < n and j < m]
    diffs = [d for d in diffs if not np.isnan(d)]
    gap = f"{np.mean(diffs):.1f} semitones" if diffs else "not measurable"

    lines = [f"{name}: {r['duration']:.1f}s long, {r['pauses']} pauses "
             f"({r['pause_time']:.1f}s), pitch range "
             f"{pitch_range(r['pitch']):.1f} semitones"
             for name, r in (("Reference", ref), ("Learner", me))]
    lines.append(f"Learner length / reference length: "
                 f"{me['duration'] / ref['duration']:.2f}")
    lines.append(f"Average intonation difference: {gap}")
    return {"measurements": "\n".join(lines)}


def audio_part(wav: bytes) -> dict:
    return {"type": "input_audio",
            "input_audio": {"data": base64.b64encode(wav).decode(), "format": "wav"}}


def assess_pronunciation(state: State) -> State:
    """The model listens to both recordings and writes the review."""
    request = f"Measurements:\n{state['measurements']}"
    if state.get("reference_text"):
        request += f"\nSentence being read: {state['reference_text']}"

    reply = ChatOpenAI(model=MODEL).invoke([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "text", "text": request},
            {"type": "text", "text": "REFERENCE recording:"},
            audio_part(state["reference_audio"]),
            {"type": "text", "text": "LEARNER recording:"},
            audio_part(state["audio"]),
        ]},
    ])
    return {"feedback": reply.text}


builder = StateGraph(State)
builder.add_node("convert_audio", convert_audio)
builder.add_node("measure_audio", measure_audio)
builder.add_node("assess_pronunciation", assess_pronunciation)
builder.add_edge(START, "convert_audio")
builder.add_edge("convert_audio", "measure_audio")
builder.add_edge("measure_audio", "assess_pronunciation")
builder.add_edge("assess_pronunciation", END)
graph = builder.compile()


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit("Usage: python pronunciation_agent_openai.py <your_voice> <reference_voice>")
    output = graph.invoke({
        "audio_path": sys.argv[1],
        "reference_audio_path": sys.argv[2],
        "reference_text": sys.argv[3] if len(sys.argv) > 3 else "",
    })
    print(output["measurements"], output["feedback"], sep="\n\n")