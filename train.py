"""Entraîne un modèle de prédiction de survie sur le Titanic et le sauvegarde dans model.joblib."""
import time

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import FEATURES_CAT, FEATURES_NUM, TitanicFeatures

RANDOM_STATE = 42

# 1. Chargement des données
df = pd.read_csv("data/train.csv")
print("Dimensions :", df.shape)
print("Valeurs manquantes :\n", df.isnull().sum()[lambda s: s > 0])
print("Taux de survie :", round(df["Survived"].mean(), 3))

X = df.drop(columns=["Survived"])
y = df["Survived"]

# 2. Séparation entraînement / validation (pour une évaluation finale honnête)
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# 3. Préparation : imputation, standardisation et encodage, appris sur X_train uniquement
preparation = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), FEATURES_NUM),
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                          OneHotEncoder(handle_unknown="ignore")), FEATURES_CAT),
])


def creer_pipeline(modele):
    return Pipeline([
        ("features", TitanicFeatures()),
        ("preparation", preparation),
        ("model", modele),
    ])


# 4. Comparaison de plusieurs modèles par validation croisée (5 folds),
#    avec une baseline naïve (toujours la classe majoritaire) comme point de référence
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
candidats = {
    "Baseline (classe majoritaire)": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE),
    "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
}
resultats = {}
for nom, modele in candidats.items():
    debut = time.time()
    scores = cross_val_score(creer_pipeline(modele), X_train, y_train, cv=cv, scoring="accuracy")
    resultats[nom] = {"accuracy_cv": scores.mean(), "ecart_type": scores.std(),
                      "temps": time.time() - debut}
resultats = pd.DataFrame(resultats).T.sort_values("accuracy_cv", ascending=False)
print("\nComparaison des modèles :\n", resultats.round(4))

# 5. Optimisation des hyperparamètres du Gradient Boosting avec GridSearchCV
param_grid = {
    "model__n_estimators": [100, 200, 300],
    "model__max_depth": [2, 3, 4],
    "model__learning_rate": [0.05, 0.1],
}
grid_search = GridSearchCV(
    creer_pipeline(GradientBoostingClassifier(random_state=RANDOM_STATE)),
    param_grid, cv=cv, scoring="accuracy", n_jobs=-1,
)
grid_search.fit(X_train, y_train)
print("\nMeilleurs paramètres :", grid_search.best_params_)
print("Meilleur score CV :", round(grid_search.best_score_, 4))

# 6. Évaluation sur le jeu de validation (jamais utilisé pendant l'optimisation)
y_pred = grid_search.best_estimator_.predict(X_val)
print("\nAccuracy validation :", round(accuracy_score(y_val, y_pred), 4))
print(confusion_matrix(y_val, y_pred))
print(classification_report(y_val, y_pred, target_names=["Décédé", "Survivant"], zero_division=0))

# 7. Réentraînement du meilleur pipeline sur toutes les données, puis sauvegarde
model = creer_pipeline(GradientBoostingClassifier(random_state=RANDOM_STATE))
model.set_params(**grid_search.best_params_)
model.fit(X, y)
joblib.dump(model, "model.joblib")
print("\nModèle sauvegardé dans model.joblib")
