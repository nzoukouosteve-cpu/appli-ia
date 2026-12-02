
import pandas as pd
df=pd.read_csv("billet_complet.csv",sep=",",encoding="utf-8")
print(df.tail())
df.info()
df.describe()
print(df.isna().sum())
df_vrai=df[df["is_genuine"] == True]
df_faux=df[df["is_genuine"] == False]