import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MESURES = ["diagonal", "height_left", "height_right", "margin_low", "margin_up", "length"]

df = pd.read_csv("billet_complet.csv")
X = df[MESURES]
Y = df["is_genuine"].astype(int)

Xtrain, Xtest, Ytrain, Ytest = train_test_split(
    X, Y, test_size=0.2, random_state=32, stratify=Y
)

modele = make_pipeline(StandardScaler(), LogisticRegression(random_state=32))
modele.fit(Xtrain, Ytrain)

joblib.dump(modele, "modele_faux_billets.pkl")
print("Modèle sauvegardé")