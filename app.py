"""Backend Flask : formulaire, prédiction et page de résultat."""
import math
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, redirect, render_template, request, url_for

ICI = Path(__file__).parent
with open(ICI / "model.pkl", "rb") as f:
    M = pickle.load(f)

app = Flask(__name__)

# nom : (libellé, min, max, pas)  — max None = pas de limite
NUMERIQUES = {
    "price": ("Prix", 0, None, "0.01"),
    "discount": ("Remise (%)", 0, 100, "1"),
    "rating": ("Note sur 5", 0, 5, "0.1"),
    "reviews": ("Nombre d'avis", 0, None, "1"),
    "stock": ("Stock", 0, None, "1"),
    "weight": ("Poids", 0, None, "0.01"),
    "warranty": ("Garantie", 0, None, "1"),
    "return_rate": ("Taux de retour", 0, 100, "0.1"),
}
CHOIX = {
    "category": ("Catégorie", {"book": "Livre", "laptop": "Ordinateur portable", "phone": "Téléphone",
                               "shirt": "Chemise", "shoes": "Chaussures", "toy": "Jouet"}),
    "brand": ("Gamme de marque", {"low": "Basse", "medium": "Moyenne", "high": "Haute"}),
    "shipping": ("Livraison", {"free": "Gratuite", "standard": "Standard", "express": "Express"}),
    "supplier_region": ("Région du fournisseur", {"africa": "Afrique", "america": "Amérique",
                                                  "asia": "Asie", "europe": "Europe"}),
    "promoted": ("En promotion", {"yes": "Oui", "no": "Non"}),
}
GROUPES = {
    "Le produit": ["category", "brand", "price", "discount", "weight", "warranty"],
    "Les clients": ["rating", "reviews", "return_rate", "promoted"],
    "La logistique": ["stock", "shipping", "supplier_region"],
}
LIBELLES = {k: v[0] for k, v in {**NUMERIQUES, **CHOIX}.items()}


def lire_formulaire(form):
    """Retourne (valeurs, erreurs). Un champ numérique vide prend la médiane."""
    valeurs, erreurs = {}, {}
    for nom, (_, mini, maxi, _) in NUMERIQUES.items():
        texte = form.get(nom, "").strip().replace(",", ".")
        if not texte:
            valeurs[nom] = M["medianes"][nom]
            continue
        try:
            v = float(texte)
        except ValueError:
            erreurs[nom] = "Saisissez un nombre."
            continue
        if not math.isfinite(v) or v < mini or (maxi is not None and v > maxi):
            erreurs[nom] = f"Entre {mini} et {maxi}." if maxi is not None else f"Au moins {mini}."
        valeurs[nom] = v
    for nom, (_, options) in CHOIX.items():
        valeurs[nom] = form.get(nom)
        if valeurs[nom] not in options:
            erreurs[nom] = "Choisissez une valeur de la liste."
    return valeurs, erreurs


def predire(valeurs):
    ligne = dict(valeurs)
    ligne["brand"] = {"low": 0, "medium": 1, "high": 2}[ligne["brand"]]
    ligne["promoted"] = {"no": 0, "yes": 1}[ligne["promoted"]]
    X = pd.DataFrame([ligne])
    modele = M["modele"]
    proba = float(modele.predict_proba(X)[0, 1])

    # Effet de chaque variable : coefficient x valeur transformée (écart à la moyenne)
    prep, reg = modele["prep"], modele["model"]
    xt = prep.transform(X)
    xt = xt.toarray() if hasattr(xt, "toarray") else xt
    effets = {}
    for nom, x, coef in zip(prep.get_feature_names_out(), xt[0], reg.coef_[0]):
        nom = nom.split("__", 1)[1]
        base = next((c for c in ("category", "shipping", "supplier_region") if nom.startswith(c + "_")), nom)
        if base == "brand":
            x -= 1
        if base == "promoted":
            x -= 0.5
        effets[base] = effets.get(base, 0) + float(coef * x)
    # Pour les variables one-hot, on centre sur la moyenne des modalités
    for base in ("category", "shipping", "supplier_region"):
        coefs = [c for n, c in zip(prep.get_feature_names_out(), reg.coef_[0]) if n.startswith(f"cat__{base}_")]
        effets[base] -= float(sum(coefs)) / len(CHOIX[base][1])
    top = sorted(effets.items(), key=lambda e: abs(e[1]), reverse=True)[:6]
    plus_grand = max(abs(v) for _, v in top) or 1
    return proba, [{"nom": LIBELLES[k], "valeur": v, "largeur": 100 * abs(v) / plus_grand} for k, v in top]


def page_accueil(valeurs, erreurs=None, exemple=None, suivant=0):
    return render_template("index.html", v=valeurs, erreurs=erreurs or {}, exemple=exemple, suivant=suivant,
                           numeriques=NUMERIQUES, choix=CHOIX, groupes=GROUPES, M=M)


@app.get("/")
def accueil():
    n = request.args.get("exemple", default=0, type=int) % len(M["exemples"])
    ex = M["exemples"][n]
    return page_accueil(ex["valeurs"], exemple=ex, suivant=(n + 1) % len(M["exemples"]))


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return redirect(url_for("accueil"))
    valeurs, erreurs = lire_formulaire(request.form)
    if erreurs:
        return page_accueil(request.form, erreurs), 400
    proba, effets = predire(valeurs)
    return render_template("result.html", v=valeurs, proba=proba, populaire=proba > 0.5,
                           effets=effets, choix=CHOIX)


if __name__ == "__main__":
    app.run(debug=False)
