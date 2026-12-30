import joblib
import pandas as pd

model = joblib.load("mental_health_model.joblib")

sample_input = pd.DataFrame([
    {
        "Age": 21,
        "Avg_Daily_Usage_Hours": 5.5,
        "Daily_Unlocks": 65,
        "Study_Hours": 4.0,
        "Physical_Activity_Hours": 1.0,
        "Sleep_Hours_Per_Night": 7.0,
        "Gender": "Male",
        "Country": "India",
        "Academic_Level": "Undergraduate",
        "Most_Used_Platform": "Instagram",
        "Purpose_Of_Use": "Entertainment",
        "Stress_Level": "Medium",
    }
])

sample_input = sample_input[list(model.feature_names_in_)]
prediction = model.predict(sample_input)
print("Prediction:", prediction[0])
