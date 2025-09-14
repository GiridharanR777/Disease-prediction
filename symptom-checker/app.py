from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np

# Load artifacts
model = pickle.load(open("models/symptom_model.pkl", "rb"))
label_encoder = pickle.load(open("models/label_encoder.pkl", "rb"))
all_symptoms = pickle.load(open("models/symptom_list.pkl", "rb"))

# FastAPI app
app = FastAPI(title="Symptom Checker API")

# Request schema
class SymptomRequest(BaseModel):
    symptoms: list[str]  # e.g. ["fever", "cough", "headache"]

# Root endpoint
@app.get("/")
def root():
    return {"message": "Symptom Checker API is running 🚑"}

# Prediction endpoint
@app.post("/predict")
def predict(req: SymptomRequest):
    # Create one-hot encoding
    input_vec = [0] * len(all_symptoms)
    for s in req.symptoms:
        if s in all_symptoms:
            input_vec[all_symptoms.index(s)] = 1

    input_vec = np.array(input_vec).reshape(1, -1)

    # Predict
    pred = model.predict(input_vec)[0]
    disease = label_encoder.inverse_transform([pred])[0]

    return {
        "input_symptoms": req.symptoms,
        "predicted_disease": disease
    }
