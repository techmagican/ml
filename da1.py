import pandas as pd

df = pd.read_csv("./Titanic-Dataset.csv")

AgeGroup = [0, 12, 18, 40, 60, 140]
kateqoria = ["usaq", "yeniyetme", "genc", "orta yasli", "qoca"]

df["yas_k"] = pd.cut(
    df["Age"],
    bins=AgeGroup,
    labels=kateqoria,
    right=True,
    include_lowest=True
)

df["Family_size"] = df["SibSp"] + 1 + df['Parch']

netice = df.groupby("Family_size")["Survived"].agg(["mean", "count"])

yaslara_gore = (
    df.groupby("Survived")["yas_k"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

# her cinsiyyetin nece faizinin sag qaldigi
sagq = (df.groupby("Sex")["Survived"].value_counts(normalize=True) * 100).round(2)

# her clasin oz daxilinde sag qalmasi
csag = (df.groupby("Pclass")["Survived"].value_counts(normalize=True) * 100).round(2)

ccsag = (
    df.groupby(["Pclass", "Sex"])["Survived"]
    .value_counts(normalize=True) * 100
).unstack().round(2)

print(yaslara_gore)
print(csag)
print(sagq)
print(ccsag)
print(netice['mean'].mul(100).round(2))
