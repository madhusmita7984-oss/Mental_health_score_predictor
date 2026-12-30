
# from fastapi import FastAPI
# from pydantic import BaseModel
# import pandas as pd
# import joblib
# from fastapi.middleware.cors import CORSMiddleware
# # Create FastAPI application
# app = FastAPI(
#     title="Mental Health Score Predictor API"
# )

# # Load the saved ML pipeline
# model = joblib.load("mental_health_model.joblib")


# # Define the input format
# class UserData(BaseModel):
#     Age: int
#     Gender: str
#     Country: str
#     Academic_Level: str
#     Most_Used_Platform: str
#     Purpose_Of_Use: str
#     Avg_Daily_Usage_Hours: float
#     Daily_Unlocks: int
#     Study_Hours: float
#     Physical_Activity_Hours: float
#     Sleep_Hours_Per_Night: float
#     Stress_Level: str


# # Create prediction endpoint
# @app.post("/predict")
# def predict(data: UserData):

#     # Convert input into DataFrame
#     input_data = pd.DataFrame([data.model_dump()])

#     # Get prediction from ML model
#     prediction = model.predict(input_data)

#     # Return result
#     return {
#         "predicted_score": round(float(prediction[0]), 2),
#         "message": "Prediction generated successfully"
#     }


# # Test whether API is running
# @app.get("/")
# def home():
#     return {
#         "message": "Mental Health Score Predictor API is running"
#     }

# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],
#     allow_methods=["*"],
#     allow_headers=["*"],
# )



from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Literal
import pandas as pd
import joblib

# Create FastAPI application
app = FastAPI(
    title="Mental Health Score Predictor API"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# Load trained ML model
model = joblib.load("mental_health_model.joblib")


# Define input validation
class UserData(BaseModel):

    Age: int = Field(gt=0, le=120)
    Gender: str
    Country: str
    Academic_Level: str
    Most_Used_Platform: str
    Purpose_Of_Use: str

    Avg_Daily_Usage_Hours: float = Field(ge=0, le=24)
    Daily_Unlocks: int = Field(ge=0)
    Study_Hours: float = Field(ge=0, le=24)
    Physical_Activity_Hours: float = Field(ge=0, le=24)
    Sleep_Hours_Per_Night: float = Field(ge=0, le=24)

    Stress_Level: Literal[
        "Low", "Medium", "High", "Very High"
    ]


# Prediction endpoint
@app.post("/predict")
def predict(data: UserData):

    input_data = pd.DataFrame([data.model_dump()])

    prediction = model.predict(input_data)

    return {
        "predicted_score": round(float(prediction[0]), 2),
        "message": "Prediction generated successfully"
    }


# Homepage endpoint
@app.get("/")
def home():

    return {
        "message": "Mental Health Score Predictor API is running"
    }
