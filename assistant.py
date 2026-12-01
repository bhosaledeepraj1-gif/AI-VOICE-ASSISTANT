import os
import sounddevice as sd
from scipy.io.wavfile import write
from faster_whisper import WhisperModel
from groq import Groq
from dotenv import load_dotenv
import edge_tts
import asyncio
import subprocess
import numpy as np

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env file or environment.")

client = Groq(api_key=GROQ_API_KEY)


print("Loading Whisper model on GPU...")
whisper_model = WhisperModel("large-v3", device="cuda", compute_type="int8_float16")

conversation = [
    {"role": "system", "content": "You are Bex, a helpful voice assistant. If asked your name, say you're Bex. Reply naturally and conversationally in 2-4 sentences for most questions. Only go longer if the person specifically asks for detail or a full explanation."}
]


def record_audio(filename="input.wav", samplerate=16000, silence_threshold=0.01, silence_duration=2.5, max_duration=15):
    print("🎤 Listening... speak now")
    
    chunk_duration = 0.1  # check audio every 0.1 seconds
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

def transcribe(filename="input.wav"):
    segments, info = whisper_model.transcribe(filename, vad_filter=True)
    text = " ".join([segment.text for segment in segments])
    return text.strip()

def ask_groq(user_text):
    conversation.append({"role": "user", "content": user_text})
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=conversation
    )
    reply = response.choices[0].message.content
    conversation.append({"role": "assistant", "content": reply})
    return reply

async def speak(text):
    communicate = edge_tts.Communicate(text, voice="en-US-JennyNeural")

    process = subprocess.Popen(
        ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", "-i", "pipe:0"],
        stdin=subprocess.PIPE
    )

    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            process.stdin.write(chunk["data"])

    process.stdin.close()
    process.wait()


def main():
    asyncio.run(speak("Hey, I'm Bex. What can I help you with?"))
    while True:
        record_audio()
        text = transcribe()
        print("You said:", text)

        if text.lower().strip() in ["quit", "exit", "stop"]:
            print("Goodbye!")
            asyncio.run(speak("it was a pleasure talking to you. if there's anything else you need, feel free to ask. "))
            break

        reply = ask_groq(text)
        print("Assistant:", reply)
        asyncio.run(speak(reply))

if __name__ == "__main__":
    main()