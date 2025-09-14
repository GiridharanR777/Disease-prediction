from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np
import pandas as pd

# -----------------------------
# Load trained model + artifacts
# -----------------------------
model = pickle.load(open("models/symptom_model.pkl", "rb"))
label_encoder = pickle.load(open("models/label_encoder.pkl", "rb"))
symptom_list = pickle.load(open("models/symptom_list.pkl", "rb"))

# Load extra datasets
disease_desc = pd.read_csv("Disease_Description.csv")  # Disease, Description
doctor_specialist = pd.read_csv("Doctor_Specialist.csv")  # Specialist, Description
doctor_vs_disease = pd.read_csv("Doctor_Versus_Disease.csv")  # Disease, Specialist

# Remedies (custom dictionary)
remedies = {
    "Flu": ["Rest", "Drink fluids", "Take paracetamol if needed"],
    "Dengue": ["Hydrate well", "Avoid NSAIDs", "Monitor platelet count"],
    "Migraine": ["Rest in dark room", "Stay hydrated", "Consider prescribed meds"],
    # Add more as needed
}

# -----------------------------
# FastAPI setup
# -----------------------------
app = FastAPI()

class SymptomInput(BaseModel):
    symptoms: list[str]

@app.post("/predict")
def predict_symptom(input_data: SymptomInput):
    # Convert input symptoms into model format
    input_vector = [0] * len(symptom_list)
    for symptom in input_data.symptoms:
        if symptom in symptom_list:
            idx = symptom_list.index(symptom)
            input_vector[idx] = 1

    input_array = np.array(input_vector).reshape(1, -1)

    # Predict disease
    prediction = model.predict(input_array)
    disease = label_encoder.inverse_transform(prediction)[0]

    # Lookup description
    desc = disease_desc.loc[disease_desc["Disease"] == disease, "Description"]
    desc = desc.values[0] if not desc.empty else "No description available"

    # Lookup remedies
    remedy_list = remedies.get(disease, ["No remedies found"])

    # Lookup specialist
    specialist = doctor_vs_disease.loc[doctor_vs_disease["Disease"] == disease, "Specialist"]
    specialist = specialist.values[0] if not specialist.empty else "General Physician"

    specialist_desc = doctor_specialist.loc[doctor_specialist["Specialist"] == specialist, "Description"]
    specialist_desc = specialist_desc.values[0] if not specialist_desc.empty else "No specialist info"

    # Final response
    return {
        "predicted_disease": disease,
        "description": desc,
        "remedies": remedy_list[:2],  # return top 2
        "doctor_specialist": specialist,
        "specialist_info": specialist_desc
    }
