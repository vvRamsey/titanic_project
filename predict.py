"""Charge model.joblib, prédit la survie des passagers de data/test.csv et écrit predictions.csv."""
import joblib
import pandas as pd

model = joblib.load("model.joblib")

test = pd.read_csv("data/test.csv")
predictions = model.predict(test)

soumission = pd.DataFrame({
    "PassengerId": test["PassengerId"],
    "Survived": predictions.astype(int),
})
soumission.to_csv("predictions.csv", index=False)

print(f"{len(soumission)} prédictions écrites dans predictions.csv")
print("Taux de survie prédit :", round(soumission["Survived"].mean(), 3))
print(soumission.head())
