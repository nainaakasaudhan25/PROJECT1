import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv(r"D:\crop_project\data\Crop_recommendation.csv")

print(df.shape)
print(df.info())
print(df.describe().T)

print(df['label'].value_counts())

print("duplicates:", df.duplicated().sum())

# Correlation
corr = df.corr(numeric_only=True)
print(corr)
plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.show()


df.hist(figsize=(12,8))
plt.show()
