from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import json
import os
import joblib
import pandas as pd
from pydantic import BaseModel
from tensorflow.keras.applications.efficientnet import preprocess_input

app = FastAPI()

# Enable CORS so your Flutter Web app can talk to this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize global variables as None
disease_model = None
crop_model = None
class_names = None

class SoilData(BaseModel):
    N: float
    P: float
    K: float
    temperature: float
    humidity: float
    ph: float
    rainfall: float
    texture: str 

@app.on_event("startup")
async def load_models():
    global disease_model, crop_model, class_names
    
    # 1. Load Disease Model (TensorFlow)
    disease_model = tf.keras.models.load_model("best_model_phase2.keras")
    
    # 2. Load Crop Model (Scikit-Learn Pipeline)
    crop_model = joblib.load("crop_model.pkl")
    
    # 3. Load Class Names
    with open("class_names.json", "r") as f:
        class_names = json.load(f)
        
    print("✅ All models and configurations loaded successfully")

# --- DISEASE DETECTION ENDPOINT ---
@app.post("/predict/disease")
async def predict_disease(file: UploadFile = File(...)):
    contents = await file.read()
    img = Image.open(io.BytesIO(contents)).convert("RGB")
    img = img.resize((224, 224))
    
    img_array = np.array(img).astype("float32")
    img_batch = np.expand_dims(img_array, axis=0)
    img_preprocessed = preprocess_input(img_batch)

    preds = disease_model.predict(img_preprocessed)[0]
    idx = np.argmax(preds)
    
    return {
        "class": class_names[idx].replace('_', ' '), 
        "confidence": float(preds[idx])
    }

# --- CROP RECOMMENDATION ENDPOINT ---
@app.post("/predict/crop")
async def recommend_crop(data: SoilData):
    # The pipeline handles scaling and One-Hot Encoding automatically
    # input_df needs to match the column names used during training
    input_df = pd.DataFrame([data.dict()])
    
    prediction = crop_model.predict(input_df)
    
    return {"suggested_crop": prediction[0]}

@app.get("/")
async def read_index():
    return FileResponse('index.html')