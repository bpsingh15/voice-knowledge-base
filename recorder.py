import sounddevice as sd
import soundfile as sf
import numpy as np
from datetime import datetime
import requests
import json

def record_audio(duration=10, sample_rate=16000):
    """
    Record audio from microphone
    """
    print(f"\n🎤 Recording for {duration} seconds...")
    print("Speak now!")
    
    # Record audio
    audio_data = sd.rec(int(duration * sample_rate), 
                       samplerate=sample_rate, 
                       channels=1, 
                       dtype='float32')
    sd.wait()
    
    print("✅ Recording finished!")
    return audio_data, sample_rate

def save_and_upload(audio_data, sample_rate):
    """
    Save audio to file and upload to API
    """
    # Generate filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"memo_{timestamp}.wav"
    
    # Save to file
    sf.write(filename, audio_data, sample_rate)
    print(f"💾 Saved as: {filename}")
    
    # Upload to API
    print("📤 Uploading and transcribing...")
    
    with open(filename, 'rb') as f:
        files = {'file': (filename, f, 'audio/wav')}
        response = requests.post('http://localhost:8000/upload-audio', files=files)
    
    if response.status_code == 200:
        result = response.json()
        print("\n✨ SUCCESS!")
        print(f"📝 Transcription: {result['transcription']}")
        print(f"🆔 Memo ID: {result['memo_id']}")
    else:
        print(f"❌ Error: {response.text}")

def search_memos(query):
    """
    Search through your memos
    """
    print(f"\n🔍 Searching for: '{query}'")
    
    response = requests.post('http://localhost:8000/search', 
                            json={'query': query, 'limit': 5})
    
    if response.status_code == 200:
        result = response.json()
        results = result['results']
        
        if not results:
            print("No results found.")
            return
        
        print(f"\n📋 Found {len(results)} results:\n")
        for i, memo in enumerate(results, 1):
            print(f"{i}. {memo['transcription'][:100]}...")
            print(f"   📅 {memo['timestamp']}")
            print(f"   📊 Relevance score: {1 - memo['_additional']['distance']:.2f}")
            print()
    else:
        print(f"❌ Error: {response.text}")

def main():
    print("=" * 50)
    print("🎙️  VOICE KNOWLEDGE BASE")
    print("=" * 50)
    
    while True:
        print("\nWhat would you like to do?")
        print("1. Record a new memo")
        print("2. Search memos")
        print("3. Exit")
        
        choice = input("\nEnter choice (1-3): ").strip()
        
        if choice == "1":
            duration = input("Recording duration in seconds (default 10): ").strip()
            duration = int(duration) if duration else 10
            
            audio_data, sample_rate = record_audio(duration)
            save_and_upload(audio_data, sample_rate)
            
        elif choice == "2":
            query = input("What do you want to search for? ").strip()
            if query:
                search_memos(query)
            else:
                print("Please enter a search query.")
                
        elif choice == "3":
            print("\n👋 Goodbye!")
            break
        else:
            print("Invalid choice. Please enter 1, 2, or 3.")

if __name__ == "__main__":
    main()