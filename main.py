import os
import time
import io
import numpy as np
import sounddevice as sd
import scipy.io.wavfile as wav
from dotenv import load_dotenv
from openai import OpenAI
from elevenlabs.client import ElevenLabs

load_dotenv()

# -------------------------------------------------------------
# Initialize Clients
# -------------------------------------------------------------
openai_client = OpenAI() 
eleven_client = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))

# -------------------------------------------------------------
# Configuration Settings
# -------------------------------------------------------------
SAMPLE_RATE = 16000 
BLOCK_DURATION = 0.1  
BLOCK_SIZE = int(SAMPLE_RATE * BLOCK_DURATION)

SILENCE_THRESHOLD = 900
SILENCE_LIMIT_SECS = 0.8
MAX_RECORDING_SECS = 8.0  

OFFICIAL_LLM = "gpt-4o-mini"  
OFFICIAL_STT = "whisper-1"     

conversation_history = [
    {"role": "system", "content": "You are a helpful voice assistant. Speak ONLY in English. Keep answers natural and brief."}
]

def get_openai_streaming_response():
    """Streams text responses word-by-word natively from OpenAI."""
    response = openai_client.chat.completions.create(
        model=OFFICIAL_LLM,
        messages=conversation_history,
        stream=True
    )
    for chunk in response:
        if chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content
def text_to_speech_stream(text_generator):
    """Converts text to PCM bytes and plays them natively on ElevenLabs' Free tier."""
    try:
        full_text = "".join(list(text_generator))
        
        if not full_text.strip():
            return

        # 1. Request standard PCM format (Allowed on ElevenLabs FREE tier)
        audio_stream = eleven_client.text_to_speech.convert(
            voice_id="JBFqnCBsd6RMkjVDRZzb",
            text=full_text,
            model_id="eleven_flash_v2_5",
            output_format="pcm_16000" 
        )
        
        audio_bytes = b"".join(audio_stream)
        
        # 2. Convert raw PCM bytes directly into a NumPy array
        audio_data = np.frombuffer(audio_bytes, dtype=np.int16)
        
        # 3. Play directly through sounddevice at 16000Hz matching the format
        sd.play(audio_data, samplerate=16000)
        sd.wait() 
        
    except Exception as e:
        print(f"\n[ElevenLabs Error] Details: {e}")
def listen_and_process():
    print(f"\n[OFFICIAL OPENAI PIPELINE ACTIVE - NO MPV]")
    print("Listening... Speak freely.")
    
    audio_buffer = []
    is_speaking = False
    silence_blocks = 0
    recording_blocks = 0
    
    max_silence_blocks = int(SILENCE_LIMIT_SECS / BLOCK_DURATION)
    max_total_blocks = int(MAX_RECORDING_SECS / BLOCK_DURATION)

    def audio_callback(indata, frames, time_info, status):
        nonlocal is_speaking, silence_blocks, audio_buffer, recording_blocks
        
        volume_norm = np.linalg.norm(indata) * 10
        audio_buffer.append(indata.copy())
        
        if is_speaking:
            recording_blocks += 1  
        
        if volume_norm > SILENCE_THRESHOLD:
            if not is_speaking:
                print("\n[Voice Detected... Recording]", end="", flush=True)
                is_speaking = True
                recording_blocks = 0
            silence_blocks = 0  
        else:
            if is_speaking:
                silence_blocks += 1

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype='int16', 
                        callback=audio_callback, blocksize=BLOCK_SIZE):
        
        while True:
            time.sleep(0.1)  
            
            force_cutoff = is_speaking and (recording_blocks >= max_total_blocks)
            natural_pause = is_speaking and (silence_blocks >= max_silence_blocks)
            
            if natural_pause or force_cutoff:
                is_speaking = False
                silence_blocks = 0
                recording_blocks = 0
                
                full_recording = np.concatenate(audio_buffer, axis=0)
                audio_buffer = [] 
                
                temp_filename = "openai_voice.wav"
                wav.write(temp_filename, SAMPLE_RATE, full_recording)
                
                try:
                    # Calculate total recording duration in seconds
                    recording_duration = len(full_recording) / SAMPLE_RATE
                    
                    # 🟢 FIX 1: Ignore accidental recording clips shorter than 1 second
                    if recording_duration < 1.0:
                        audio_buffer = []
                        print(" [Ignored background noise/click]")
                        print("\nListening... Speak freely.")
                        continue

                    with open(temp_filename, "rb") as f:
                        transcript = openai_client.audio.transcriptions.create(
                            model=OFFICIAL_STT, 
                            file=f, 
                            language="en"
                        )
                    
                    user_text = transcript.text.strip()
                    
                    # 🟢 FIX 2: List of common Whisper hallucinations to completely ignore
                    hallucinations = [
                        "thank you", "thank you.", "bye.", "bye", "all right. bye.",
                        "i hope you enjoyed the conversation", "thank you for watching"
                    ]
                    
                    if user_text.lower() in hallucinations or len(user_text) <= 2:
                        # Skip processing if it's just a whisper hallucination
                        audio_buffer = []
                    else:
                        print(f"You: {user_text}")
                        conversation_history.append({"role": "user", "content": user_text})
                        
                        print("AI is replying...", end="", flush=True)
                        text_gen = get_openai_streaming_response()
                        text_to_speech_stream(text_gen)
                        print(" Done.")
                        
                except Exception as e:
                    print(f"\n[Transcription Error] Details: {e}")
if __name__ == "__main__":
    listen_and_process()