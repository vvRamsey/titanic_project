"""Préparation des données partagée entre train.py et predict.py."""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

FEATURES_NUM = ["Age", "Fare", "SibSp", "Parch", "FamilySize"]
FEATURES_CAT = ["Pclass", "Sex", "Embarked", "Title", "IsAlone", "HasCabin"]

TITRES = {
    "Mr": "Mr", "Miss": "Miss", "Mrs": "Mrs", "Master": "Master",
    "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs",
}


class TitanicFeatures(BaseEstimator, TransformerMixin):
    """Crée de nouvelles variables à partir des colonnes brutes du Titanic."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        # Titre extrait du nom (Mr, Mrs, Miss, Master...), les titres rares sont regroupés
        titre = X["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
        X["Title"] = titre.map(TITRES).fillna("Rare")
        # Taille de la famille à bord et passager seul ou non
        X["FamilySize"] = X["SibSp"] + X["Parch"] + 1
        X["IsAlone"] = (X["FamilySize"] == 1).astype(int)
        # Cabine connue ou non (souvent liée à la classe et à l'emplacement sur le pont)
        X["HasCabin"] = X["Cabin"].notna().astype(int)
        return X[FEATURES_NUM + FEATURES_CAT]
