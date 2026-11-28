import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# 1. Synthesize clinical dataset
np.random.seed(42)
n_samples = 1000
gender = np.random.choice([0, 1], size=n_samples, p=[0.5, 0.5])
symptom_severity = np.random.uniform(1, 10, size=n_samples)
target = (symptom_severity > 6.0).astype(int)

for idx in range(n_samples):
    if gender[idx] == 1 and symptom_severity[idx] > 5.5 and symptom_severity[idx] < 7.0:
        target[idx] = 0

df = pd.DataFrame({
    'severity': symptom_severity,
    'gender': gender,
    'urgent': target
})

X = df[['severity']]
y = df['urgent']
sensitive_features = df['gender']

X_train, X_test, y_train, y_test, sens_train, sens_test = train_test_split(
    X, y, sensitive_features, test_size=0.3, random_state=42
)

# 2. Evaluate model & check selection rate disparity
base_estimator = RandomForestClassifier(random_state=42)
base_estimator.fit(X_train, y_train)
preds = base_estimator.predict(X_test)

sr_group_0 = preds[sens_test == 0].mean()
sr_group_1 = preds[sens_test == 1].mean()

print("=== PRE-MITIGATION FAIRNESS AUDIT ===")
print(f"Selection Rate for Group 0 (Male):   {sr_group_0:.3f}")
print(f"Selection Rate for Group 1 (Female): {sr_group_1:.3f}")
print(f"Selection Rate Disparity:            {abs(sr_group_0 - sr_group_1):.3f}")