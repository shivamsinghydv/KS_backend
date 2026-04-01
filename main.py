from fastapi import FastAPI, UploadFile, File

from fastapi.responses import FileResponse
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import json
import os
from tensorflow.keras.applications.efficientnet import preprocess_input

app = FastAPI()

# Global variables for the model and class names
model = None
class_names = None

@app.on_event("startup")
async def load_model():
    global model, class_names
    # Load Model once on startup
    model = tf.keras.models.load_model("best_model_phase2.keras")
    with open("class_names.json", "r") as f:
        class_names = json.load(f)
    print("✅ Model and Classes loaded successfully")


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    img = Image.open(io.BytesIO(contents)).convert("RGB")
    img = img.resize((224, 224))
    
    img_array = np.array(img).astype("float32")
    img_batch = np.expand_dims(img_array, axis=0)
    img_preprocessed = preprocess_input(img_batch)

    preds = model.predict(img_preprocessed)[0]
    idx = np.argmax(preds)
    
    return {
        "class": class_names[idx].replace('_', ' '), 
        "confidence": float(preds[idx])
    }


@app.get("/")
async def read_index():
    # Ensure index.html exists in the same directory
    return FileResponse('index.html') 


# from fastapi import FastAPI, UploadFile, File
# from pydantic import BaseModel
# import joblib
# import pandas as pd
# # import your_image_library (torch/tensorflow) for disease detection

# app = FastAPI()

# # Load the models at startup
# crop_model = joblib.load("crop_model.pkl")
# # disease_model = load_your_disease_model("disease_model.h5")

# # Define the schema for the Soil Form
# class SoilData(BaseModel):
#     N: float
#     P: float
#     K: float
#     temperature: float
#     humidity: float
#     ph: float
#     rainfall: float
#     texture: str  # "Sandy", "Loamy", or "Clayey"

# @app.post("/predict/crop")
# async def recommend_crop(data: SoilData):
#     # Convert Pydantic model to DataFrame for the sklearn pipeline
#     input_df = pd.DataFrame([data.dict()])
    
#     # The pipeline handles scaling and One-Hot Encoding automatically
#     prediction = crop_model.predict(input_df)
    
#     return {"suggested_crop": prediction[0]}

# # Your existing disease detection endpoint
# @app.post("/predict/disease")
# async def detect_disease(file: UploadFile = File(...)):
#     # Your existing logic here
#     return {"status": "disease detected"}