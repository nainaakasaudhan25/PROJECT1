# src/train_model.py
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import numpy as np

df = pd.read_csv(r"D:\crop_project\data\Crop_recommendation.csv")

X = df.drop("label", axis=1)
y = df["label"]

le = LabelEncoder()
y_enc = le.fit_transform(y)
print("Label classes:", le.classes_)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

# Random fORest Model
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))


cv_scores = cross_val_score(model, X_scaled, y_enc, cv=5)
print("CV scores:", cv_scores, "mean:", np.mean(cv_scores))


feat_importances = model.feature_importances_
for f, imp in zip(X.columns, feat_importances):
    print(f, round(imp, 4))


params = {'n_estimators': [100, 200], 'max_depth': [None, 10, 20]}
gs = GridSearchCV(RandomForestClassifier(random_state=42), params, cv=3, n_jobs=-1)
gs.fit(X_train, y_train)
print("Best Params:", gs.best_params_, "Best Score:", gs.best_score_)

#  Save model, scaler, encoder
joblib.dump(model, "../models/crop_model.joblib")
joblib.dump(scaler, "../models/scaler.joblib")
joblib.dump(le, "../models/label_encoder.joblib")
print("✅ Saved model, scaler, encoder.")
