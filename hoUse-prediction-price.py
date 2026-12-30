import numpy as np
import pandas as pd

# 1. Create a sample dataset (500 houses)
np.random.seed(42)
n = 500
area = np.random.randint(500, 3500, n)          # square feet
bedrooms = np.random.randint(1, 6, n)
bathrooms = np.random.randint(1, 4, n)
age = np.random.randint(0, 30, n)               # years old

# Price follows a pattern plus some random noise
price = (area * 3000) + (bedrooms * 200000) + (bathrooms * 150000) - (age * 20000) + 500000
price = price + np.random.normal(0, 300000, n)

df = pd.DataFrame({
    "area": area,
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "age": age,
    "price": price.round()
})
print(df.head())

# 2. Split inputs (X) and target (y)
X = df[["area", "bedrooms", "bathrooms", "age"]].values
y = df["price"].values

# 3. Train/test split (80/20)
split = int(0.8 * n)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# 4. Train linear regression
X_train_b = np.c_[np.ones(len(X_train)), X_train]
X_test_b = np.c_[np.ones(len(X_test)), X_test]
weights = np.linalg.pinv(X_train_b.T @ X_train_b) @ X_train_b.T @ y_train

# 5. Predict and evaluate
pred = X_test_b @ weights
r2 = 1 - np.sum((y_test - pred) ** 2) / np.sum((y_test - y_test.mean()) ** 2)
print("R2 score:", round(r2, 3))

# 6. Predict a new house: 1500 sqft, 3 bed, 2 bath, 5 years old
new_house = np.array([1, 1500, 3, 2, 5])
print("Predicted price:", round(new_house @ weights))