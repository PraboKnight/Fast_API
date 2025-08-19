from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np

# Load saved model and scaler
try:
    model = joblib.load("iris_model.pkl")
    scaler = joblib.load("scaler.pkl")
except Exception as e:
    raise RuntimeError(f"Error loading model files: {e}")

# Initialize FastAPI app
app = FastAPI(title="Iris Classification API", description="Predict Iris flower species using ML model")

# Define input schema
class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

# Define output schema
class IrisOutput(BaseModel):
    prediction: str
    confidence: float = None

@app.get("/")
def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "message": "Iris Classification API is running"}

@app.post("/predict", response_model=IrisOutput)
def predict(input_data: IrisInput):
    try:
        # Convert input to array
        features = np.array([[input_data.sepal_length,
                              input_data.sepal_width,
                              input_data.petal_length,
                              input_data.petal_width]])
        
        # Scale input
        features_scaled = scaler.transform(features)
        
        # Prediction
        prediction = model.predict(features_scaled)[0]
        confidence = np.max(model.predict_proba(features_scaled))

        return IrisOutput(prediction=prediction, confidence=round(float(confidence), 3))

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction error: {str(e)}")

@app.get("/model-info")
def model_info():
    """Return model metadata"""
    return {
        "model_type": "Logistic Regression",
        "problem_type": "Classification",
        "classes": list(model.classes_),
        "features": ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    }
