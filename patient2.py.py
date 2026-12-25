import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Load dataset
data = pd.read_csv("heart_failure_clinical_records_dataset.csv")

# Features and target
X = data.drop("DEATH_EVENT", axis=1)
y = data["DEATH_EVENT"]

# Train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LogisticRegression(max_iter=5000)
model.fit(X_train, y_train)

print("✅ Model Trained Successfully!\n")



# ---------------- USER INPUT ----------------

age = int(input("Enter Age: "))
anaemia = int(input("Anaemia (0 = No, 1 = Yes): "))
diabetes = int(input("Diabetes (0 = No, 1 = Yes): "))
high_bp = int(input("High Blood Pressure (0 = No, 1 = Yes): "))
ejection_fraction = int(input("Ejection Fraction (20-80): "))
serum_creatinine = float(input("Serum Creatinine (e.g. 1.2): "))
serum_sodium = int(input("Serum Sodium (e.g. 135): "))
platelets = float(input("Platelets count: "))
sex = int(input("Sex (0 = Female, 1 = Male): "))
smoking = int(input("Smoking (0 = No, 1 = Yes): "))
cpk=int(input("creatinine phosphokinase:"))
time=int(input("Follow-up period(days):"))





# Extra inputs (not in dataset but useful)
height = float(input("Enter Height (in meters): "))
weight = float(input("Enter Weight (in kg): "))
blood_sugar = float(input("Enter Blood Sugar level: "))
blood_group = input("Enter Blood Group (A/B/AB/O): ")




# Calculate BMI
bmi = weight / (height ** 2)
print("BMI:", round(bmi, 2))




# Prepare data for prediction
input_data = [[age, anaemia, diabetes,cpk, ejection_fraction, high_bp,
               platelets, serum_creatinine, serum_sodium,
               sex, smoking,time]]



# Prediction
###prediction = model.predict(input_data)
import pandas as pd

input_df = pd.DataFrame(input_data, columns=X.columns)
prediction = model.predict(input_df)

print("\n🔍 Prediction Result:")
if prediction[0] == 1:
    print("✅ Low Risk of Heart Failure")
else:
    print("⚠️ High Risk of Heart Failure")
