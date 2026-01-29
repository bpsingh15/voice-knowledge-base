from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import weaviate
from weaviate.classes.config import Configure, Property, DataType
from weaviate.classes.query import MetadataQuery
from sentence_transformers import SentenceTransformer
import whisper
import tempfile
import os
from datetime import datetime
import json

app = FastAPI()

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Whisper model (using 'base' for speed)
print("Loading Whisper model...")
whisper_model = whisper.load_model("base")
print("Whisper model loaded!")

# Initialize embedding model
print("Loading embedding model...")
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
print("Embedding model loaded!")

# Connect to Weaviate (v4 syntax)
client = weaviate.connect_to_local(
    host="localhost",
    port=8080
)

# Create schema if it doesn't exist
def setup_schema():
    try:
        # Check if collection exists
        if client.collections.exists("VoiceMemo"):
            print("Schema already exists")
        else:
            # Create collection with v4 syntax
            client.collections.create(
                name="VoiceMemo",
                description="A transcribed voice memo",
                vectorizer_config=Configure.Vectorizer.none(),  # We provide our own vectors
                properties=[
                    Property(
                        name="transcription",
                        data_type=DataType.TEXT,
                        description="The transcribed text from the voice memo"
                    ),
                    Property(
                        name="timestamp",
                        data_type=DataType.DATE,
                        description="When the memo was recorded"
                    ),
                    Property(
                        name="duration",
                        data_type=DataType.NUMBER,
                        description="Duration of the audio in seconds"
                    )
                ]
            )
            print("Schema created")
    except Exception as e:
        print(f"Schema setup error: {e}")

setup_schema()

@app.get("/")
def read_root():
    return {"message": "Voice Knowledge Base API is running!"}

@app.post("/upload-audio")
async def upload_audio(file: UploadFile = File(...)):
    """
    Upload an audio file, transcribe it, and store in vector database
    """
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_file:
            content = await file.read()
            temp_file.write(content)
            temp_path = temp_file.name
        
        # Transcribe with Whisper
        print(f"Transcribing audio...")
        result = whisper_model.transcribe(temp_path)
        transcription = result["text"]
        
        # Get duration (approximate from Whisper output)
        duration = len(transcription.split()) * 0.4  # rough estimate
        
        # Create embedding
        embedding = embedding_model.encode(transcription).tolist()
        
        # Store in Weaviate (v4 syntax)
        collection = client.collections.get("VoiceMemo")
        
        memo_uuid = collection.data.insert(
            properties={
                "transcription": transcription,
                "timestamp": datetime.now(),
                "duration": duration
            },
            vector=embedding
        )
        
        # Clean up temp file
        os.unlink(temp_path)
        
        return {
            "success": True,
            "transcription": transcription,
            "memo_id": str(memo_uuid),
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        print(f"Upload error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/search")
async def search_memos(query: dict):
    """
    Search through voice memos using semantic search
    """
    try:
        search_text = query.get("query", "")
        limit = query.get("limit", 5)
        
        # Create embedding for search query
        query_embedding = embedding_model.encode(search_text).tolist()
        
        # Search in Weaviate (v4 syntax)
        collection = client.collections.get("VoiceMemo")
        
        response = collection.query.near_vector(
            near_vector=query_embedding,
            limit=limit,
            return_metadata=MetadataQuery(distance=True)
        )
        
        # Format results
        memos = []
        for obj in response.objects:
            memos.append({
                "transcription": obj.properties["transcription"],
                "timestamp": obj.properties["timestamp"].isoformat(),
                "duration": obj.properties["duration"],
                "_additional": {
                    "distance": obj.metadata.distance
                }
            })
        
        return {
            "success": True,
            "query": search_text,
            "results": memos
        }
        
    except Exception as e:
        print(f"Search error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/memos")
async def get_all_memos():
    """
    Get all voice memos
    """
    try:
        collection = client.collections.get("VoiceMemo")
        
        response = collection.query.fetch_objects(
            limit=100
        )
        
        # Format results
        memos = []
        for obj in response.objects:
            memos.append({
                "transcription": obj.properties["transcription"],
                "timestamp": obj.properties["timestamp"].isoformat(),
                "duration": obj.properties["duration"]
            })
        
        return {
            "success": True,
            "count": len(memos),
            "memos": memos
        }
        
    except Exception as e:
        print(f"Get memos error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/memos")
async def delete_all_memos():
    """
    Delete all memos (useful for testing)
    """
    try:
        client.collections.delete("VoiceMemo")
        setup_schema()
        return {"success": True, "message": "All memos deleted"}
    except Exception as e:
        print(f"Delete error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Clean shutdown
@app.on_event("shutdown")
def shutdown_event():
    client.close()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)