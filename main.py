import pandas as pd

# load data
df = pd.read_csv("churn.csv")

# clean data
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna()
df = df.drop("customerID", axis=1)

# encode categorical
df = pd.get_dummies(df, drop_first=True)

# split features/target
X = df.drop("Churn_Yes", axis=1)
y = df["Churn_Yes"]

from sklearn.model_selection import train_test_split

# train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# logistic regression
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

print("Logistic Regression")
print("Accuracy:", accuracy_score(y_test, y_pred_lr))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_lr))
print("Report:\n", classification_report(y_test, y_pred_lr))

from sklearn.ensemble import RandomForestClassifier

# random forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

print("\nRandom Forest")
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_rf))
print("Report:\n", classification_report(y_test, y_pred_rf))

# feature importance
fi = pd.Series(rf.feature_importances_, index=X.columns)
print("\nTop Features:\n", fi.sort_values(ascending=False).head(10))