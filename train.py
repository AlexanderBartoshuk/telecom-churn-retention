import numpy as np 
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

df = pd.read_csv("Telco-Customer-Churn.csv")

df = df.drop(columns=["customerID"])
df = df[df["tenure"] > 0]
df["TotalCharges"] = df["TotalCharges"].astype(float)
df = df.drop_duplicates()
df = df.drop(columns=["gender"])

df["Churn"] = df["Churn"].map({"Yes":1, "No":0})

services = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
df["total_services"] = (df[services] == "Yes").sum(axis=1)

df["average_check"] = df["TotalCharges"] / df["tenure"]

df["is_high_risk"] = ((df["Contract"] == "Month-to-month") & (df["InternetService"] == "Fiber optic")).astype(int)

X = df.drop(columns=["Churn"])
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split (
    X,y,
    test_size=0.2,
    random_state= 42,
    stratify=y
)

print(df["Churn"].value_counts(normalize=True)*100)


print(X_train.shape, X_test.shape)
print("Доля оттока в train", y_train.mean())
print("Доля оттока в test", y_test.mean())


nums_cols = X_train.select_dtypes(include = ["int64", "float64"]).columns.tolist() # числовые колонки
cat_cols = X_train.select_dtypes(include=["object", "string"]).columns.tolist() # текстовые колонки

processor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), nums_cols),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols)
    ]
)

X_train_processed = processor.fit_transform(X_train)
X_test_processed = processor.transform(X_test)

log_reg = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
log_reg.fit(X_train_processed, y_train)


y_pred = log_reg.predict(X_test_processed)
y_proba = log_reg.predict_proba(X_test_processed)[:,1]


print("ROG-AUG: ", round(roc_auc_score(y_test,y_proba), 4))
print("\nОтчет по классификации:\n", classification_report(y_test, y_pred))
print("Матрица ошибок:\n", confusion_matrix(y_test, y_pred))


rf_model = RandomForestClassifier(

    n_estimators=230,
    max_depth=25,
    class_weight="balanced",
    random_state=42
)

rf_model.fit(X_train_processed, y_train)

y_pred_rf = rf_model.predict(X_test_processed)
y_proba_rf = rf_model.predict_proba(X_test_processed)[:,1]

print("--- Random Forest ---")
print("ROG-AUG: ", round(roc_auc_score(y_test,y_proba_rf), 4))
print("\nОтчет по классификации:\n", classification_report(y_test, y_pred_rf))
print("Матрица ошибок:\n", confusion_matrix(y_test, y_pred_rf))


ratio = (y_train==0).sum() / (y_train == 1).sum()

xgb_model = XGBClassifier(
    n_estimators = 350,
    learning_rate = 0.03,
    max_depth=5,               # неглубокие деревья лучше защищают от переобучения в бустинге
    subsample=0.8,             # каждое дерево обучается на 80% случайных строк
    colsample_bytree=0.8,      # и на 80% случайных признаков
    scale_pos_weight=ratio,    # аналог class_weight="balanced"
    eval_metric="auc",         # оптимизируем метрику ROC-AUC
    random_state=42
)

xgb_model.fit(X_train_processed, y_train)

y_pred_xgb = xgb_model.predict(X_test_processed)
y_proba_xgb = xgb_model.predict_proba(X_test_processed)[:, 1]

print("\n--- XGBoost ---")
print("ROC-AUC:", round(roc_auc_score(y_test, y_proba_xgb), 4))
print("\nОтчет по классификации:\n", classification_report(y_test, y_pred_xgb))
print("Матрица ошибок:\n", confusion_matrix(y_test, y_pred_xgb))

feature_names = processor.get_feature_names_out()

importances = pd.DataFrame({
    "feature": feature_names,
    "importance": xgb_model.feature_importances_
}).sort_values(by="importance", ascending=False)


importances["feature"] = importances["feature"].str.replace("num__", "").str.replace("cat__", "")

print("\n--- Топ-10 самых важных признаков ---")
print(importances.head(10).to_string(index=False))

def get_retention_offer(row, proba):
    if proba < 0.5:
        return "Действий не требуется"
    if row["is_high_risk"] == 1:
        return "Скидка 20% при переходе на годовой контракт + бесплатная диагностика линии"
    if row["Contract"] == "Month-to-month":
        return "Предложить годовой тариф со скидкой 15%"
    if row["PaymentMethod"] == "Electronic check":
        return "Бонус 200 руб. за подключение автоплатежа"
    return "Персональный звонок менеджера + пакет допуслуг на 1 месяц бесплатно"

results = X_test.copy()
results["churn_probability"] = y_proba_xgb.round(3)
results["recommended_action"] = [
    get_retention_offer(row, prob) 
    for (_, row), prob in zip(results.iterrows(), y_proba_xgb)
]

print("\n------------ Примеры рекомендаций для отдела удержания ----------------")
print(results[["Contract", "InternetService", "MonthlyCharges", "churn_probability", "recommended_action"]].head(10).to_string())

import joblib

joblib.dump(processor, "processor.joblib")
joblib.dump(xgb_model, "xgb_model.joblib")
print("Модель и обработчик успешно сохранены!")



