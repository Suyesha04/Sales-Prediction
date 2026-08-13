
# ==========================================
# SALES PREDICTION USING PYTHON
# ==========================================

# -------------------------------
# STEP 1 : Import Libraries
# -------------------------------

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

import joblib

# -------------------------------
# STEP 2 : Load Dataset
# -------------------------------

df = pd.read_csv("dataset/Advertising.csv")

print("\nFirst Five Rows")
print(df.head())

print("\nDataset Shape")
print(df.shape)

print("\nDataset Information")
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())

print("\nStatistical Summary")
print(df.describe())

# -------------------------------
# STEP 3 : Correlation
# -------------------------------

plt.figure(figsize=(8,6))
sns.heatmap(df.corr(), annot=True, cmap="Blues")
plt.title("Correlation Matrix")
plt.savefig("images/correlation_matrix.png")
plt.show()

# -------------------------------
# STEP 4 : Features and Target
# -------------------------------

X = df[['TV','Radio','Newspaper']]
y = df['Sales']

# -------------------------------
# STEP 5 : Train-Test Split
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -------------------------------
# STEP 6 : Train Model
# -------------------------------

model = LinearRegression()

model.fit(X_train, y_train)

# -------------------------------
# STEP 7 : Prediction
# -------------------------------

y_pred = model.predict(X_test)

# -------------------------------
# STEP 8 : Evaluation
# -------------------------------

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\nModel Performance")

print("Mean Absolute Error :", mae)

print("Mean Squared Error :", mse)

print("Root Mean Squared Error :", rmse)

print("R2 Score :", r2)

# -------------------------------
# STEP 9 : Actual vs Predicted
# -------------------------------

plt.figure(figsize=(7,6))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Sales")

plt.ylabel("Predicted Sales")

plt.title("Actual vs Predicted Sales")

plt.savefig("images/actual_vs_predicted.png")

plt.show()

# -------------------------------
# STEP 10 : Save Model
# -------------------------------

joblib.dump(model, "models/sales_prediction_model.pkl")

print("\nModel Saved Successfully!")

# -------------------------------
# STEP 11 : Predict New Data
# -------------------------------

new_data = [[230, 37, 69]]

prediction = model.predict(new_data)

print("\nPredicted Sales:", prediction[0])