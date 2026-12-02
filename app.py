import joblib
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)
modele = joblib.load("modele_faux_billets.pkl")

# (nom de la colonne, libellé affiché, exemple dans le champ)
CHAMPS = [
    ("diagonal", "Diagonale", "ex. 171.99"),
    ("height_left", "Hauteur gauche", "ex. 103.95"),
    ("height_right", "Hauteur droite", "ex. 103.81"),
    ("margin_low", "Marge basse", "ex. 4.12"),
    ("margin_up", "Marge haute", "ex. 3.05"),
    ("length", "Longueur", "ex. 113.20"),
]
MESURES = [nom for nom, _, _ in CHAMPS]


@app.route("/", methods=["GET", "POST"])
def accueil():
    resultat = None
    if request.method == "POST":
        billet = pd.DataFrame([{m: float(request.form[m]) for m in MESURES}])
        proba = modele.predict_proba(billet)[0, 1]
        resultat = ("VRAI" if proba >= 0.5 else "FAUX", round(proba * 100, 1))
    return render_template("index.html", champs=CHAMPS, resultat=resultat)


if __name__ == "__main__":
    app.run(debug=True)