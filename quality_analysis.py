import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt

data = pd.read_excel("QUALITY & DEFECT REDUCTION.xlsx")


data["DefectRate"] = data["DefectCount"] / data["ProductionUnits"]


X = data[["Vibration","Temperature","Pressure","EnergyConsumption","ProductionUnits"]]


y = data["DefectRate"]


X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2)


model = RandomForestRegressor()
model.fit(X_train,y_train)


importance = model.feature_importances_


plt.bar(X.columns, importance)
plt.title("Feature Importance")
plt.show()