# ==================================================
# 00_Validate_Models.py
# Stage 02 - Saved Model Restoration and Validation
# ==================================================

import os
import sys
import pickle
import numpy as np
import pandas as pd
import sklearn

# Section 1: Environment and directory verification

print("=" * 60)
print("ENVIRONMENT VERIFICATION")
print("=" * 60)

print("Python executable:", sys.executable)
print("Python version:", sys.version)
print("NumPy version:", np.__version__)
print("Pandas version:", pd.__version__)
print("Scikit-learn version:", sklearn.__version__)

model_path = "../Saved_Models/"

print("\nCurrent directory:", os.getcwd())
print("Model directory:", os.path.abspath(model_path))
print("Model directory exists:", os.path.isdir(model_path))

print("\nAvailable model files:")

for filename in sorted(os.listdir(model_path)):
    if filename.endswith(".pkl"):
        print(filename)# ==================================================
# Section 2: Restore Manual SVR Scenario A
# ==================================================

print("\n" + "=" * 60)
print("MANUAL SVR SCENARIO A - MODEL RESTORATION")
print("=" * 60)

# Restore trained SVR model
with open(model_path + "SVR_Manual_A.pkl", "rb") as file:
    loaded_model = pickle.load(file)

# Restore fitted X scaler
with open(model_path + "X_Scaler_A.pkl", "rb") as file:
    loaded_sc = pickle.load(file)

# Restore fitted Y scaler
with open(model_path + "Y_Scaler_A.pkl", "rb") as file:
    loaded_scy = pickle.load(file)

# Restore feature column order
with open(model_path + "Feature_Columns_A.pkl", "rb") as file:
    feature_columns = pickle.load(file)

# Verify restored components
print("Restored model:", type(loaded_model).__name__)
print("Restored X scaler:", type(loaded_sc).__name__)
print("Restored Y scaler:", type(loaded_scy).__name__)
print("Restored feature columns:", feature_columns)

print("\nManual SVR Scenario A restored successfully.")# ==================================================
# Section 3: Manual SVR Scenario A Prediction
# ==================================================

print("\n" + "=" * 60)
print("MANUAL SVR SCENARIO A - PREDICTION")
print("=" * 60)

# Step 1: Raw user input

age = 35
sex = "male"
bmi = 27.5
children = 2
smoker = "yes"

print("\nRaw input:")
print(age, sex, bmi, children, smoker)

# Step 2: Manual categorical encoding

sex_male = 1 if sex == "male" else 0
smoker_yes = 1 if smoker == "yes" else 0

# Step 3: Create input DataFrame

input_data = pd.DataFrame({
    "age": [age],
    "bmi": [bmi],
    "children": [children],
    "sex_male": [sex_male],
    "smoker_yes": [smoker_yes]
})

# Step 4: Ensure original feature column order

input_data = input_data[feature_columns]

print("\nEncoded input:")
print(input_data)

# Step 5: Scale input features

input_scaled = loaded_sc.transform(input_data)

print("\nScaled input:")
print(input_scaled)

# Step 6: Predict scaled target

prediction_scaled = loaded_model.predict(input_scaled)

print("\nScaled prediction:")
print(prediction_scaled)

# Step 7: Restore original target scale

prediction = loaded_scy.inverse_transform(
    prediction_scaled.reshape(-1, 1)
)

print("\nFinal prediction:")
print(prediction)

# Step 8: Compare with original reference prediction

reference_prediction = 22405.26
current_prediction = prediction[0, 0]

difference = abs(current_prediction - reference_prediction)

print("\nReference prediction:", reference_prediction)
print("Current prediction:", round(current_prediction, 2))
print("Absolute difference:", difference)

print("Validation passed:",
      np.isclose(current_prediction,
                 reference_prediction,
                 rtol=0,
                 atol=0.005))# ==================================================
# Section 4: Restore Manual SVR Scenario B
# ==================================================

print("\n" + "=" * 60)
print("MANUAL SVR SCENARIO B - MODEL RESTORATION")
print("=" * 60)

# Restore trained SVR model
with open(model_path + "SVR_Manual_B.pkl", "rb") as file:
    loaded_model_B = pickle.load(file)

# Restore fitted X scaler
with open(model_path + "X_Scaler_B.pkl", "rb") as file:
    loaded_sc_B = pickle.load(file)

# Restore feature column order
with open(model_path + "Feature_Columns_B.pkl", "rb") as file:
    feature_columns_B = pickle.load(file)

# Verify restored components
print("Restored model:", type(loaded_model_B).__name__)
print("Restored X scaler:", type(loaded_sc_B).__name__)
print("Restored feature columns:", feature_columns_B)

print("\nManual SVR Scenario B restored successfully.")# ==================================================
# Section 5: Manual SVR Scenario B Prediction
# ==================================================

print("\n" + "=" * 60)
print("MANUAL SVR SCENARIO B - PREDICTION")
print("=" * 60)

# Step 1: Ensure original feature column order

input_data_B = input_data[feature_columns_B]

print("\nEncoded input:")
print(input_data_B)

# Step 2: Scale input features

input_scaled_B = loaded_sc_B.transform(input_data_B)

print("\nScaled input:")
print(input_scaled_B)

# Step 3: Predict target directly

prediction_B = loaded_model_B.predict(input_scaled_B)

print("\nFinal prediction:")
print(prediction_B)

# Step 4: Extract individual prediction

current_prediction_B = prediction_B[0]

print("\nManual SVR A prediction:",
      round(current_prediction, 2))

print("Manual SVR B prediction:",
      round(current_prediction_B, 2))# ==================================================
# Section 6: Restore Pipeline SVR Scenario A
# ==================================================

print("\n" + "=" * 60)
print("PIPELINE SVR SCENARIO A - MODEL RESTORATION")
print("=" * 60)

# Restore complete fitted model

with open(model_path + "SVR_Pipeline_A.pkl", "rb") as file:
    loaded_pipeline_A = pickle.load(file)

# Verify outermost restored object

print("Restored object:",
      type(loaded_pipeline_A).__name__)

# Access fitted internal pipeline

print("Restored internal regressor:",
      type(loaded_pipeline_A.regressor_).__name__)

print("Restored pipeline steps:",
      loaded_pipeline_A.regressor_.named_steps.keys())

# Verify fitted target scaler

print("Restored Y scaler:",
      type(loaded_pipeline_A.transformer_).__name__)

print("\nPipeline SVR Scenario A restored successfully.")# ==================================================
# Section 7: Pipeline SVR Scenario A Prediction
# ==================================================

print("\n" + "=" * 60)
print("PIPELINE SVR SCENARIO A - PREDICTION")
print("=" * 60)

# Step 1: Create raw input DataFrame

raw_input = pd.DataFrame({
    "age": [age],
    "sex": [sex],
    "bmi": [bmi],
    "children": [children],
    "smoker": [smoker]
})

print("\nRaw input DataFrame:")
print(raw_input)

# Step 2: Predict using restored pipeline

prediction_pipeline_A = loaded_pipeline_A.predict(raw_input)

current_prediction_pipeline_A = prediction_pipeline_A.item()

print("\nPipeline SVR A prediction:")
print(prediction_pipeline_A)

# Step 3: Compare Manual A and Pipeline A

difference_A = abs(
    current_prediction - current_prediction_pipeline_A
)

print("\nManual SVR A prediction:",
      current_prediction)

print("Pipeline SVR A prediction:",
      current_prediction_pipeline_A)

print("Absolute difference:", difference_A)

print("Manual vs Pipeline A equivalent:",
      np.isclose(current_prediction,
                 current_prediction_pipeline_A,
                 rtol=0,
                 atol=1e-8))# ==================================================
# Section 8: Restore Pipeline SVR Scenario B
# ==================================================

print("\n" + "=" * 60)
print("PIPELINE SVR SCENARIO B - MODEL RESTORATION")
print("=" * 60)

# Restore complete fitted pipeline

with open(model_path + "SVR_Pipeline_B.pkl", "rb") as file:
    loaded_pipeline_B = pickle.load(file)

# Verify restored pipeline

print("Restored object:",
      type(loaded_pipeline_B).__name__)

print("Restored pipeline steps:",
      loaded_pipeline_B.named_steps.keys())

print("\nPipeline SVR Scenario B restored successfully.")# ==================================================
# Section 9: Pipeline SVR Scenario B Prediction
# ==================================================

print("\n" + "=" * 60)
print("PIPELINE SVR SCENARIO B - PREDICTION")
print("=" * 60)

# Step 1: Display raw input

print("\nRaw input DataFrame:")
print(raw_input)

# Step 2: Predict using restored pipeline

prediction_pipeline_B = loaded_pipeline_B.predict(raw_input)

current_prediction_pipeline_B = prediction_pipeline_B.item()

print("\nPipeline SVR B prediction:")
print(prediction_pipeline_B)

# Step 3: Compare Manual B and Pipeline B

difference_B = abs(
    current_prediction_B - current_prediction_pipeline_B
)

print("\nManual SVR B prediction:",
      current_prediction_B)

print("Pipeline SVR B prediction:",
      current_prediction_pipeline_B)

print("Absolute difference:", difference_B)

print("Manual vs Pipeline B equivalent:",
      np.isclose(current_prediction_B,
                 current_prediction_pipeline_B,
                 rtol=0,
                 atol=1e-8))# ==================================================
# Section 10: Multi-input Prediction Validation
# ==================================================

print("\n" + "=" * 60)
print("MULTI-INPUT PREDICTION EQUIVALENCE")
print("=" * 60)

# Step 1: Create multiple raw input test cases

test_cases = pd.DataFrame({
    "age":      [35, 18, 25, 40, 50, 64, 35, 35, 35, 35],
    "sex":      ["male", "female", "male", "female", "male",
                 "female", "male", "female", "male", "male"],
    "bmi":      [27.5, 18.5, 22.0, 30.0, 35.0,
                 40.0, 27.5, 27.5, 40.0, 27.5],
    "children": [2, 0, 1, 3, 4, 0, 2, 2, 2, 5],
    "smoker":   ["yes", "no", "no", "yes", "yes",
                 "no", "no", "yes", "yes", "yes"]
})

print("\nRaw test cases:")
print(test_cases)

# Step 2: Manual categorical encoding

encoded_cases = pd.DataFrame({
    "age": test_cases["age"],
    "bmi": test_cases["bmi"],
    "children": test_cases["children"],
    "sex_male": (test_cases["sex"] == "male").astype(int),
    "smoker_yes": (test_cases["smoker"] == "yes").astype(int)
})

print("\nEncoded test cases:")
print(encoded_cases)

# Step 3: Manual SVR Scenario A

X_test_A = encoded_cases[feature_columns]

X_test_scaled_A = loaded_sc.transform(X_test_A)

pred_scaled_A = loaded_model.predict(X_test_scaled_A)

pred_manual_A = loaded_scy.inverse_transform(
    pred_scaled_A.reshape(-1, 1)
).ravel()

# Step 4: Manual SVR Scenario B

X_test_B = encoded_cases[feature_columns_B]

X_test_scaled_B = loaded_sc_B.transform(X_test_B)

pred_manual_B = loaded_model_B.predict(
    X_test_scaled_B
).ravel()

# Step 5: Pipeline SVR Scenario A

pred_pipeline_A = loaded_pipeline_A.predict(
    test_cases
).ravel()

# Step 6: Pipeline SVR Scenario B

pred_pipeline_B = loaded_pipeline_B.predict(
    test_cases
).ravel()

# Step 7: Calculate absolute differences

diff_A = np.abs(pred_manual_A - pred_pipeline_A)

diff_B = np.abs(pred_manual_B - pred_pipeline_B)

# Step 8: Verify numerical equivalence

equivalent_A = np.isclose(
    pred_manual_A,
    pred_pipeline_A,
    rtol=0,
    atol=1e-8
)

equivalent_B = np.isclose(
    pred_manual_B,
    pred_pipeline_B,
    rtol=0,
    atol=1e-8
)

# Step 9: Consolidate results

results = pd.DataFrame({
    "Manual_A": pred_manual_A,
    "Pipeline_A": pred_pipeline_A,
    "Difference_A": diff_A,
    "Equivalent_A": equivalent_A,
    "Manual_B": pred_manual_B,
    "Pipeline_B": pred_pipeline_B,
    "Difference_B": diff_B,
    "Equivalent_B": equivalent_B
})

results.index = [
    "TC{:02d}".format(i + 1)
    for i in range(len(test_cases))
]

print("\nPrediction comparison:")
print(results.to_string())

# Step 10: Final validation summary

print("\n" + "=" * 60)
print("FINAL VALIDATION SUMMARY")
print("=" * 60)

print("Total test cases:", len(test_cases))

print("Total predictions:", len(test_cases) * 4)

print("Scenario A maximum difference:", diff_A.max())

print("Scenario B maximum difference:", diff_B.max())

print("All Scenario A equivalent:", equivalent_A.all())

print("All Scenario B equivalent:", equivalent_B.all())

print("Overall validation passed:",
      equivalent_A.all() and equivalent_B.all())

# Step 11: Export validation evidence

results.to_csv("Multi_Input_Validation_Results.csv")

print("\nValidation results saved successfully.")