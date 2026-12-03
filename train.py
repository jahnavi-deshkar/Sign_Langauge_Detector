import pickle

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


with open("./data.pickle", "rb") as data_file:
    data_dict = pickle.load(data_file)

data = np.asarray(data_dict["data"])
labels = np.asarray(data_dict["labels"])
feature_size = data.shape[1]
if feature_size != 42:
    raise ValueError(f"Expected 42 features per hand, got {feature_size}.")

x_train, x_test, y_train, y_test = train_test_split(
    data,
    labels,
    test_size=0.2,
    shuffle=True,
    stratify=labels,
    random_state=42,
)

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    random_state=42,
)
model.fit(x_train, y_train)
y_predict = model.predict(x_test)
score = accuracy_score(y_test, y_predict)

print(f"Test accuracy: {score:.2%} ({len(y_test)} samples; feature_size={feature_size})")

with open("model.p", "wb") as model_file:
    pickle.dump(
        {
            "model": model,
            "classes": np.unique(labels),
            "feature_size": feature_size,
        },
        model_file,
    )
