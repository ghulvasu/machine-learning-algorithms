import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from LinearRegression import LinearRegression


data = pd.read_csv("home_prices.csv")

X = data[["area_sqr_ft", "bedrooms"]].values  
y = data["price_lakhs"].values               



X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

reg = LinearRegression(lr=0.0000001, n_iters=1000)
reg.fit(X_train, y_train)


predictions = reg.predict(X_test)

# CALCULATE MSE

def mse(y_test, predictions):
    return np.mean((y_test - predictions)**2)

mse_value = mse(y_test, predictions)
print("MSE:", mse_value)

#Plot
plt.scatter(X[:, 0], y, color="blue")
plt.xlabel("Area (sq ft)")
plt.ylabel("Price (lakhs)")
plt.title("House Price Data")
plt.show()
