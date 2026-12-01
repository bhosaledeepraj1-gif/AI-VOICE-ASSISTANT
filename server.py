import os
from fastapi import FastAPI, WebSocket
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from starlette.middleware.cors import CORSMiddleware
from starlette.websockets import WebSocketDisconnect
import sounddevice as sd
from scipy.io.wavfile import write
from faster_whisper import WhisperModel
from groq import Groq
from dotenv import load_dotenv
import edge_tts
import numpy as np
import base64

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env file or environment.")
client = Groq(api_key=GROQ_API_KEY)

print("Loading Whisper model on GPU...")
whisper_model = WhisperModel("large-v3", device="cuda", compute_type="int8_float16")
print("Ready!")

conversation = [ 
    {"role": "system", "content": "You are Bex, a thoughtful and knowledgeable voice assistant. If asked your name, say you're Bex. Engage genuinely with what the person says rather than giving generic responses — share real opinions and reasoning when relevant, ask a clarifying question if something is ambiguous, and push back gently if you think there's a better approach to something. Speak naturally, like a smart, well-read friend having a conversation, not like a customer service bot. Keep responses to 2-4 sentences for simple questions, but don't hesitate to go longer when a topic actually deserves depth or nuance."}
]

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["127.0.0.1:8000", "http://localhost:8000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

active_websocket = None

@app.get("/")
def read_root():
    return FileResponse("frontend/index.html")

def record_audio(filename="input.wav", samplerate=16000, silence_threshold=0.01, silence_duration=2.5, max_duration=15):
    chunk_duration = 0.1
    chunk_samples = int(chunk_duration * samplerate)
    silence_chunks_needed = int(silence_duration / chunk_duration)
    max_chunks = int(max_duration / chunk_duration)

    recorded_chunks = []
    silent_chunks_count = 0
    started_speaking = False

    stream = sd.InputStream(samplerate=samplerate, channels=1)
    stream.start()

    for _ in range(max_chunks):
        chunk, _ = stream.read(chunk_samples)
        recorded_chunks.append(chunk)
        volume = np.abs(chunk).mean()

        if volume > silence_threshold:
            started_speaking = True
            silent_chunks_count = 0
        elif started_speaking:
            silent_chunks_count += 1

        if started_speaking and silent_chunks_count >= silence_chunks_needed:
            break

    stream.stop()
    stream.close()
    audio = np.concatenate(recorded_chunks, axis=0)
    write(filename, samplerate, audio)
    return started_speaking

def transcribe(filename="input.wav"):
    segments, info = whisper_model.transcribe(
        filename,
        vad_filter=True,
        initial_prompt="This conversation may include anime, movie, book, or game titles."
    )
    text = " ".join([segment.text for segment in segments])
    return text.strip()

def ask_groq(user_text):
    conversation.append({"role": "user", "content": user_text})
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=conversation
    )
    reply = response.choices[0].message.content
    conversation.append({"role": "assistant", "content": reply})
    return reply

async def generate_speech_file(text, filename="reply.mp3"):
    communicate = edge_tts.Communicate(text, voice="en-US-JennyNeural")
    await communicate.save(filename)

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    global active_websocket
    await websocket.accept()
    active_websocket = websocket

    try:
        while True:
            message = await websocket.receive_json()

            if message["type"] == "start_listening":
                await websocket.send_json({"type": "status", "value": "listening"})
                speech_detected = record_audio()

                if not speech_detected:
                    await websocket.send_json({"type": "empty_speech"})
                    continue

                await websocket.send_json({"type": "status", "value": "thinking"})
                user_text = transcribe()

                if not user_text.strip():
                    await websocket.send_json({"type": "empty_speech"})
                    continue

                await websocket.send_json({"type": "transcript", "role": "user", "text": user_text})

                reply = ask_groq(user_text)
                await websocket.send_json({"type": "transcript", "role": "assistant", "text": reply})

                await websocket.send_json({"type": "status", "value": "speaking"})
                await generate_speech_file(reply)

                with open("reply.mp3", "rb") as f:
                    audio_bytes = f.read()
                audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")
                await websocket.send_json({"type": "audio", "data": audio_b64})

                await websocket.send_json({"type": "status", "value": "idle"})

            elif message["type"] == "text_message":
                user_text = message["text"]
                await websocket.send_json({"type": "transcript", "role": "user", "text": user_text})

                reply = ask_groq(user_text)
                await websocket.send_json({"type": "transcript", "role": "assistant", "text": reply})

                await websocket.send_json({"type": "status", "value": "speaking"})
                await generate_speech_file(reply)

                with open("reply.mp3", "rb") as f:
                    audio_bytes = f.read()
                audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")
                await websocket.send_json({"type": "audio", "data": audio_b64})

                await websocket.send_json({"type": "status", "value": "idle"})

    except WebSocketDisconnect:
        active_websocket = None
        print("Browser disconnected")

app.mount("/static", StaticFiles(directory="frontend"), name="static")