import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib

df = pd.read_csv("data/sample.csv")
df = df.fillna(0)

X = df.drop("click", axis=1)
y = df["click"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LogisticRegression(max_iter=100)
model.fit(X_train, y_train)

joblib.dump(model, "models/model.pkl")

print("Model trained!")
