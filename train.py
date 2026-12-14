import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

# Colonnes utilisées pour la prédiction
COLONNES_NUM = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
COLONNES_CAT = ["Sex", "Embarked"]

# 1. Chargement des données d'entraînement
df = pd.read_csv("data/train.csv")
X = df[COLONNES_NUM + COLONNES_CAT]
y = df["Survived"]

# 2. Préparation des données : valeurs manquantes + encodage
preparation = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), COLONNES_NUM),
    ("cat", make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore")
    ), COLONNES_CAT),
])

# 3. Pipeline complet : préparation + modèle
model = make_pipeline(
    preparation,
    RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
)

# 4. Évaluation par validation croisée (5 folds)
scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")
print(f"Accuracy moyenne en validation croisée : {scores.mean():.3f}")

# 5. Entraînement sur toutes les données et sauvegarde
model.fit(X, y)
joblib.dump(model, "model.joblib")
print("Modèle sauvegardé dans model.joblib")
