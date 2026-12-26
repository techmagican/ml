import pandas as pd

df = pd.read_csv("./Titanic-Dataset.csv")

# umumi yolcularin nece faizinin sag qaldigini tapdim
sd_percent = df["Survived"].value_counts(normalize=True).mul(100).round(2)



# Nece setir ve sutun oldugunu tapdim
print(f"Setir sayi : {df.shape[0]}  Sutun sayi : {df.shape[1]} ")

#bos xana faizleri
print(df.isna().mean().mul(100).sort_values(ascending = False ).round(2))

print("Nece faizin sag qaldigi :")
print(sd_percent)
print(df.nunique())
