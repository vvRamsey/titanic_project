# Titanic — Prédiction de la survie des passagers

Projet de machine learning supervisé réalisé pour la compétition Kaggle
[Titanic - Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic).

**Objectif :** prédire si un passager a survécu (`Survived` = 1) ou non (0) à partir de ses
informations (classe, sexe, âge, famille à bord, prix du billet, port d'embarquement…).
C'est un problème de **classification binaire**.

## Structure du projet

```
titanic_project/
├── data/
│   ├── train.csv        # 891 passagers avec la variable cible Survived
│   └── test.csv         # 418 passagers à prédire (PassengerId 892 à 1309)
├── features.py          # création des nouvelles variables (partagé par train et predict)
├── train.py             # exploration, comparaison de modèles, optimisation, sauvegarde
├── predict.py           # chargement du modèle et génération de predictions.csv
├── model.joblib         # pipeline entraîné (préparation + modèle)
├── predictions.csv      # fichier de soumission Kaggle (PassengerId,Survived)
├── requirements.txt     # versions des bibliothèques
└── README.md
```

## Installation et exécution

Python 3.9.6.

```bash
pip install -r requirements.txt
python train.py      # entraîne le modèle et crée model.joblib
python predict.py    # crée predictions.csv
```

## Démarche

1. **Exploration** : 891 passagers, 38,4 % de survivants. Valeurs manquantes :
   `Age` (177), `Cabin` (687), `Embarked` (2).
2. **Nouvelles variables** (`features.py`) :
   - `Title` : titre extrait du nom (Mr, Mrs, Miss, Master, Rare) ;
   - `FamilySize` = SibSp + Parch + 1 et `IsAlone` (passager seul) ;
   - `HasCabin` : cabine connue ou non.
   Les colonnes `Name`, `Ticket`, `Cabin` et `PassengerId` ne sont pas utilisées directement.
3. **Préparation** dans un pipeline scikit-learn (apprise uniquement sur les données d'entraînement) :
   - variables numériques (Age, Fare, SibSp, Parch, FamilySize) : imputation par la médiane puis `StandardScaler` ;
   - variables catégorielles (Pclass, Sex, Embarked, Title, IsAlone, HasCabin) : imputation par la valeur
     la plus fréquente puis `OneHotEncoder`.
4. **Comparaison de modèles** (validation croisée stratifiée à 5 folds sur 80 % des données) :

   | Modèle | Accuracy CV | Écart-type |
   |---|---|---|
   | Logistic Regression | 0,827 | 0,024 |
   | Gradient Boosting | 0,824 | 0,024 |
   | Random Forest | 0,817 | 0,010 |
   | Baseline (classe majoritaire) | 0,617 | 0,003 |

   Tous les modèles battent nettement la baseline naïve qui prédit toujours « décédé » (61,7 %) :
   ils apprennent donc bien quelque chose d'utile.

5. **Optimisation** du Gradient Boosting avec `GridSearchCV` (18 combinaisons × 5 folds) :
   meilleurs paramètres `learning_rate=0.05`, `max_depth=4`, `n_estimators=100`,
   accuracy CV = **0,829**.
6. **Évaluation** sur les 20 % de validation jamais utilisés pendant l'optimisation :
   accuracy = **0,799** (rappel de 0,88 pour les décédés et 0,67 pour les survivants).
7. **Modèle final** : le pipeline optimisé est réentraîné sur les 891 passagers puis sauvegardé
   dans `model.joblib` avec `joblib.dump()`.

## Résultats

`predict.py` charge `model.joblib` et produit `predictions.csv` (418 lignes, 36,1 % de survivants prédits)
au format attendu par Kaggle :

```
PassengerId,Survived
892,0
893,0
894,0
```

## Limites et pistes d'amélioration

- Petit dataset (891 passagers) : les scores varient de quelques points selon le découpage.
- L'âge, souvent manquant, est remplacé par la médiane ; on pourrait l'estimer selon le titre et la classe.
- Pistes : exploiter le pont (première lettre de `Cabin`) ou les groupes de billets, tester d'autres
  modèles (SVM, XGBoost) ou un ensemble de modèles (vote).
- Le fichier `model.joblib` ne doit être chargé qu'avec les versions de `requirements.txt` et
  uniquement s'il provient d'une source de confiance.
