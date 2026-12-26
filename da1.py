import pandas as pd

df = pd.read_csv("./Titanic-Dataset.csv")

age_bins = [0, 12, 18, 40, 60, 140]
age_labels = ["usaq", "yeniyetme", "genc", "orta yasli", "qoca"]

df["AgeGroup"] = pd.cut(
    df["Age"],
    bins=age_bins,
    labels=age_labels,
    right=True,
    include_lowest=True
)

df["Family_size"] = df["SibSp"] + 1 + df["Parch"]

family_survival_stats = df.groupby("Family_size")["Survived"].agg(["mean", "count"])

age_group_share_by_survival = (
    df.groupby("Survived")["AgeGroup"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

# her cinsiyyetin nece faizinin sag qaldigi
survival_by_sex = (df.groupby("Sex")["Survived"].value_counts(normalize=True) * 100).round(2)

# her clasin oz daxilinde sag qalmasi
survival_by_class = (df.groupby("Pclass")["Survived"].value_counts(normalize=True) * 100).round(2)

survival_by_class_and_sex = (
    df.groupby(["Pclass", "Sex"])["Survived"]
    .value_counts(normalize=True) * 100
).unstack().round(2)

print(age_group_share_by_survival)
print(survival_by_class)
print(survival_by_sex)
print(survival_by_class_and_sex)
print(family_survival_stats['mean'].mul(100).round(2))
