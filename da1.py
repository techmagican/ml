import pandas as pd

df = pd.read_csv("./Titanic-Dataset.csv")


#her cinsiyyetin nece faizinin sag qaldigi

sagq = (df.groupby("Sex")['Survived'].value_counts(normalize=True)*100).round(2)

# her clasin oz daxilinde sag qalmasi

csag = (df.groupby("Pclass")["Survived"].value_counts(normalize=True)*100).round(2)


ccsag = (df.groupby(["Pclass" , "Sex"])["Survived"].value_counts(normalize=True)*100).unstack().round(2)

print(csag)
print(sagq)
print(ccsag)
