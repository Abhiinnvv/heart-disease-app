import pandas as pd
import numpy as np

np.random.seed(42)
n = 3000

data = {
    "Age": np.random.randint(25, 80, n),
    "Gender": np.random.choice(["Male", "Female"], n),
    "Blood Pressure": np.random.randint(90, 180, n),
    "Cholesterol Level": np.random.randint(150, 300, n),
    "Exercise Habits": np.random.choice(["Yes", "No"], n),
    "Smoking": np.random.choice(["Yes", "No"], n),
    "Family Heart Disease": np.random.choice(["Yes", "No"], n),
    "Diabetes": np.random.choice(["Yes", "No"], n),
    "BMI": np.round(np.random.uniform(18, 35, n), 1)
}

df = pd.DataFrame(data)

# ************ NEW IMPROVED TARGET LOGIC ************
risk = (
    (df["Age"] - 40) * 0.3 +
    (df["Blood Pressure"] - 120) * 0.2 +
    (df["Cholesterol Level"] - 180) * 0.25 +
    (df["BMI"] - 25) * 0.2 +
    (df["Smoking"] == "Yes") * 8 +
    (df["Diabetes"] == "Yes") * 7 +
    (df["Exercise Habits"] == "No") * 5 +
    (df["Family Heart Disease"] == "Yes") * 6
)

# Normalize risk
risk = (risk - risk.min()) / (risk.max() - risk.min())

# Convert to binary 0/1
df["Heart Disease Status"] = (risk > 0.45).astype(int)

df.to_csv("heart_simplified.csv", index=False)
print("NEW realistic dataset generated!")
