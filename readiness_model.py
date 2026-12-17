import numpy as np
import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib   

np.random.seed(42)
num_days = 200


sleep_hours = np.round(np.random.uniform(4.5,9.0,num_days),1)
soreness = np.random.randint(1,11,num_days)
yesterday_volume  = np.random.randint(500,4500,num_days)
days_since_rest = np.random.randint(0,7, num_days)


df = pd.DataFrame({
    "sleep_hours": sleep_hours,
    "soreness": soreness,
    "yesterday_volume": yesterday_volume,
    "days_since_rest": days_since_rest,
})

recovery_score = (
    (df["sleep_hours"] * 10)
    - (df["soreness"] * 6)
    - (df["days_since_rest"] * 5)
    - (df["yesterday_volume"] / 300)
    + np.random.normal(0, 5, num_days)
)

df["ready_to_push"] = (recovery_score > 15).astype(int)


print("First 5 rows of our dataset:")
print(df.head())

print("\nCount of Ready (1) vs Recover (0) days:")

print(df["ready_to_push"].value_counts())

print("\nAverage stats for Recover (0) vs Ready (1):")

print(df.groupby("ready_to_push").mean().round(2))





X = df[["sleep_hours", "soreness", "yesterday_volume", "days_since_rest"]]
y = df["ready_to_push"]


X_train, X_test, y_train, y_test = train_test_split(
    X,y, test_size = 0.2, random_state = 42
)


model = RandomForestClassifier(n_estimators = 100, random_state = 42)
model.fit(X_train,y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print(f"\nModel Exam Accuracy: {accuracy *100:.1f}%" )


importances = pd.Series(model.feature_importances_, index=X.columns)
print("\nWhat the AI Learned the most:")
print(importances.sort_values(ascending=False).round(3))


today = pd.DataFrame([{
    "sleep_hours": 5.5,
    "soreness": 7,
    "yesterday_volume": 3200,
    "days_since_rest": 4,
}])

pred = model.predict(today)[0]

proba = model.predict_proba(today)[0][1]
readiness_score = round(proba * 100, 1)


if pred == 1:
    advice = "Push Hard!"
else:
    advice = "Take a Recovery Day!"

print(f"\nToday's Readiness Score: {readiness_score}/100 -> {advice}")  



joblib.dump(model, "readiness_model.joblib")



