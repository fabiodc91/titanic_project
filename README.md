# Titanic — Prédiction de la survie des passagers

Modèle de machine learning qui prédit si un passager du Titanic a survécu, à partir des données de la compétition Kaggle [Titanic - Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic/).

## Contenu

| Fichier | Rôle |
|---|---|
| `data/train.csv`, `data/test.csv` | Données de la compétition |
| `train.py` | Prépare les données, évalue le modèle et l'entraîne, puis le sauvegarde dans `model.joblib` |
| `predict.py` | Charge `model.joblib` et génère `predictions.csv` pour les passagers de `test.csv` |
| `model.joblib` | Modèle entraîné |
| `predictions.csv` | Prédictions au format Kaggle (`PassengerId,Survived`) |
| `requirements.txt` | Versions des bibliothèques |

## Méthode

- **Variables utilisées :** `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked`.
- **Préparation :** valeurs manquantes remplacées par la médiane (numériques) ou la valeur la plus fréquente (catégorielles), puis encodage one-hot de `Sex` et `Embarked`.
- **Modèle :** `RandomForestClassifier` (200 arbres, profondeur maximale 6), dans un pipeline scikit-learn avec la préparation.
- **Résultat :** accuracy moyenne de 0,823 en validation croisée (5 folds).

## Utilisation

```bash
pip install -r requirements.txt
python train.py
python predict.py
```
