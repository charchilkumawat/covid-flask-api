import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
import joblib

# Load data
data = pd.read_csv(r"C:\Users\dell\Desktop\api_test\covid_toy - covid_toy.csv")

target = "has_covid"
X = data.drop(columns=[target])
y = data[target]


cat_cols = ["gender", "fever", "cough", "city"]
num_cols = ["age"]


X[num_cols] = SimpleImputer(strategy="median").fit_transform(X[num_cols])
X[cat_cols] = SimpleImputer(strategy="most_frequent").fit_transform(X[cat_cols])


for col in cat_cols:
    X[col] = LabelEncoder().fit_transform(X[col])

X = X.values
y = y.values


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

joblib.dump(model, "logistic_model.pkl")

print(" FINAL MODEL TRAINED (NUMPY BASED)")
