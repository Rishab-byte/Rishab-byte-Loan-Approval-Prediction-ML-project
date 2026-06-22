import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.metrics import roc_curve
from sklearn.metrics import roc_auc_score

data = pd.read_csv('loan_approval_realistic_dataset.csv')

rows_before = len(data)

data = data.drop_duplicates()

print(data.to_string())


data['Income'] = data['Income'].fillna(data['Income'].median())
data['Credit_Score'] = data['Credit_Score'].fillna(
    data['Credit_Score'].median())
data['Loan_Amount'] = data['Loan_Amount'].fillna(data['Loan_Amount'].median())
data['Employment_Years'] = data['Employment_Years'].fillna(
    data['Employment_Years'].median())

print(data.isnull().sum())
print(data.to_string())

x = data[['Credit_Score', 'Employment_Years', 'Income', 'Loan_Amount']]

y = data['Loan_Status']

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.25,
    random_state=42
)

loan_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)


loan_model.fit(x_train, y_train)

y_pred = loan_model.predict(x_test)
accuracy = accuracy_score(y_test, y_pred)

confu_mat = confusion_matrix(y_test, y_pred)

print(classification_report(y_test, y_pred))

importance = loan_model.feature_importances_

feature_importance = pd.DataFrame({
    'Feature': x.columns,
    'Importance': importance
})

feature_importance = feature_importance.sort_values(
    by='Importance',
    ascending=False
)

print(feature_importance)

plt.figure(figsize=(8, 5))

plt.bar(
    feature_importance['Feature'],
    feature_importance['Importance']
)

plt.title("Feature Importance")
plt.xlabel("Features")
plt.ylabel("Importance Score")

plt.tight_layout()
plt.savefig("feature_importance.png", dpi=300)

plt.show()


print(data['Loan_Status'].unique())

y_prob = loan_model.predict_proba(x_test)

print(y_prob[:5])

y_test_binary = (y_test == "Passed").astype(int)

y_prob_passed = loan_model.predict_proba(x_test)[:, 1]

auc_score = roc_auc_score(
    y_test_binary,
    y_prob_passed
)

print("AUC:", auc_score)

fpr, tpr, thresholds = roc_curve(
    y_test_binary,
    y_prob_passed
)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"AUC = {auc_score:.3f}"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")

plt.legend()
plt.tight_layout()
plt.savefig("roc_curve.png", dpi=300)

plt.show()
