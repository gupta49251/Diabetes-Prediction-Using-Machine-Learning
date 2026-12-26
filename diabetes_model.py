# Diabetes prediction using machine learning
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 1. Load the data
data = pd.read_csv("diabetes.csv")

# 2. A value of 0 is impossible in these columns, so treat it as missing
columns = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
data[columns] = data[columns].replace(0, float("nan"))

X = data.drop("Outcome", axis=1)
y = data["Outcome"]

# 3. Split into training (80%) and testing (20%) data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 4. Fill missing values, scale the data and train the model
model = make_pipeline(SimpleImputer(strategy="median"),
                      StandardScaler(),
                      LogisticRegression(class_weight="balanced"))
model.fit(X_train, y_train)

# 5. Test the model
predicted = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, predicted) * 100, 1), "%")
print("Recall (diabetes cases found):", round(recall_score(y_test, predicted) * 100, 1), "%")
print("Confusion matrix:")
print(confusion_matrix(y_test, predicted))

# 6. Predict for a new person
print("\nEnter details for a prediction")
values = {}
for name in X.columns:
    values[name] = [float(input(name + ": "))]

chance = model.predict_proba(pd.DataFrame(values))[0][1]
print("Estimated chance of diabetes:", round(chance * 100, 1), "%")
