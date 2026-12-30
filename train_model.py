"""Entraîne le modèle (mêmes étapes que model.ipynb) et le sauvegarde dans model.pkl."""
import pickle
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier,
                              GradientBoostingClassifier, RandomForestClassifier)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ICI = Path(__file__).parent
NUM = ["price", "discount", "rating", "reviews", "stock", "weight", "warranty", "return_rate"]
CAT = ["category", "shipping", "supplier_region"]
MARQUE = {"low": 0, "medium": 1, "high": 2}
OUI_NON = {"no": 0, "yes": 1}

df = pd.read_csv(ICI / "products_dataset.csv").drop(columns="id")
medianes = {c: float(df[c].median()) for c in NUM}
for c in NUM:
    df[c] = df[c].fillna(medianes[c])
for c in ["shipping", "supplier_region"]:
    df[c] = df[c].fillna(df[c].mode()[0])

taux = {c: {k: float(v) for k, v in df.groupby(c)["popular"].apply(lambda s: (s == "yes").mean()).items()}
        for c in ["category", "brand", "shipping", "supplier_region", "promoted"]}

X = df.drop(columns="popular")
y = df["popular"].map(OUI_NON)
X["promoted"] = X["promoted"].map(OUI_NON)
X["brand"] = X["brand"].map(MARQUE)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

prep = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                      ("scaler", StandardScaler())]), NUM),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore"))]), CAT),
], remainder="passthrough")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

modeles = {
    "Régression logistique": LogisticRegression(max_iter=2000, random_state=42),
    "KNN": KNeighborsClassifier(),
    "SVM": CalibratedClassifierCV(SVC(random_state=42), ensemble=False),
    "Arbre de décision": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Bagging": BaggingClassifier(random_state=42),
    "AdaBoost": AdaBoostClassifier(random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}
comparaison = []
for nom, modele in modeles.items():
    s = cross_validate(Pipeline([("prep", prep), ("model", modele)]), X_train, y_train,
                       cv=cv, scoring=["f1", "roc_auc"])
    comparaison.append({"nom": nom, "f1": s["test_f1"].mean(), "auc": s["test_roc_auc"].mean()})
comparaison.sort(key=lambda r: r["f1"], reverse=True)

recherche = GridSearchCV(
    Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=2000, random_state=42))]),
    {"model__C": [0.01, 0.1, 1, 10]}, cv=cv, scoring="f1")
recherche.fit(X_train, y_train)
modele = recherche.best_estimator_

pred = modele.predict(X_test)
proba = modele.predict_proba(X_test)[:, 1]
scores = {"Accuracy": accuracy_score(y_test, pred), "Précision": precision_score(y_test, pred),
          "Rappel": recall_score(y_test, pred), "F1-score": f1_score(y_test, pred),
          "AUC-ROC": roc_auc_score(y_test, proba)}

# Quelques vrais produits du jeu de test pour le bouton "exemple"
inv_marque = {v: k for k, v in MARQUE.items()}
exemples = []
for i, ligne in X_test.head(20).iterrows():
    e = ligne.to_dict()
    e["brand"] = inv_marque[e["brand"]]
    e["promoted"] = "yes" if e["promoted"] else "no"
    exemples.append({"id": int(i) + 1, "valeurs": e, "reel": "yes" if y_test[i] else "no"})

with open(ICI / "model.pkl", "wb") as f:
    pickle.dump({"modele": modele, "medianes": medianes, "scores": scores,
                 "matrice": confusion_matrix(y_test, pred).tolist(),
                 "comparaison": comparaison, "taux": taux, "exemples": exemples,
                 "C": recherche.best_params_["model__C"]}, f)

print("Meilleur C :", recherche.best_params_["model__C"])
for nom, v in scores.items():
    print(f"{nom} : {v:.3f}")
print("model.pkl enregistré")
