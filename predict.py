import joblib
import pandas as pd

COLONNES = ["Pclass", "Age", "SibSp", "Parch", "Fare", "Sex", "Embarked"]

# 1. Chargement du modèle entraîné
model = joblib.load("model.joblib")

# 2. Chargement des passagers à prédire
test = pd.read_csv("data/test.csv")

# 3. Prédictions
predictions = model.predict(test[COLONNES])

# 4. Sauvegarde au format demandé
resultat = pd.DataFrame({
    "PassengerId": test["PassengerId"],
    "Survived": predictions
})
resultat.to_csv("predictions.csv", index=False)
print(f"{len(resultat)} prédictions enregistrées dans predictions.csv")
