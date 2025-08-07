from fastapi import FastAPI, UploadFile, Form, File
from fastapi.middleware.cors import CORSMiddleware
from faster_whisper import WhisperModel
import os
import json

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/api/transcribe")
async def transcribe_audio(audio: UploadFile = File(...), date: str = Form(...)):
    temp_path = f"/tmp/{audio.filename}"
    with open(temp_path, "wb") as f:
        f.write(await audio.read())

    model = WhisperModel("tiny", device="cpu")
    segments, _ = model.transcribe(temp_path)

    full_text = " ".join([s.text.strip() for s in segments])

    output = {
        "date": date,
        "user": "dikshita",
        "summary": full_text
    }

    save_path = f"/Users/dikshitamustoori/Desktop/daily_summary/{date.replace('/', '_')}.json"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(output, f, indent=2)

    return {"status": "success", "file": save_path}
