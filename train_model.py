import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("malicious_phish.csv")

# Convert labels
data["label"] = data["type"].apply(
    lambda x: 0 if x == "benign" else 1
)

# URL Length
data["url_length"] = data["url"].apply(len)

# Digit Count
data["digits"] = data["url"].apply(
    lambda x: sum(c.isdigit() for c in x)
)

# Number of dots
data["dots"] = data["url"].apply(
    lambda x: x.count(".")
)

# HTTPS present
data["https"] = data["url"].apply(
    lambda x: 1 if "https" in x.lower() else 0
)

# Special characters
data["special_chars"] = data["url"].apply(
    lambda x: sum(
        c in "@#$%^&*()_-+=[]{}|\\/:;<>?"
        for c in x
    )
)

# Features
X = data[
    [
        "url_length",
        "digits",
        "dots",
        "https",
        "special_chars"
    ]
]

# Target
y = data["label"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train
model.fit(X_train, y_train)

# Predict
pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(
    y_test,
    pred
)

print("Accuracy =", accuracy)

# Graph
plt.hist(data["url_length"])

plt.title("URL Length Distribution")

plt.xlabel("URL Length")

plt.ylabel("Count")

plt.show()