# DEPENDENCIES ------>
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np

np.random.seed(42) #NEW
data_dict = pickle.load(open("./data.pickle", "rb"))
data = np.asarray(data_dict["data"])
labels = np.asarray(data_dict["labels"])
x_train, x_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, shuffle=True, stratify=labels)
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    random_state=42
)
model.fit(x_train, y_train)
y_predict = model.predict(x_test)
score = accuracy_score(y_predict, y_test)

print("{}% classified correctly".format(score * 100))
f = open("model.p", "wb")
pickle.dump({
    "model": model,
    "classes": np.unique(labels),
    "feature_size": data.shape[1]
}, f)
f.close()

