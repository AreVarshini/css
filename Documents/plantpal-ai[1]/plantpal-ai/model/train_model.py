import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

X = np.array([
    [25, 60, 1.5], [30, 40, 2.5], [22, 80, 0.5],
    [35, 30, 3.5], [20, 90, 1.0], [28, 50, 2.0]
])
y = [1, 0, 1, 0, 1, 0]  # 1 = plant-friendly

model = LogisticRegression()
model.fit(X, y)
joblib.dump(model, "model/plant_model.pkl")
