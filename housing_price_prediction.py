import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Load dataset
df = pd.read_csv("Housing.csv")

# Convert all object columns to numerical values
object_columns = df.select_dtypes(include=['object']).columns

for col in object_columns:
    df[col] = pd.factorize(df[col])[0]

# Features and target
X = df.drop("price", axis=1)
y = df["price"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Calculate error
mae = mean_absolute_error(y_test, y_pred)

print("Housing Price Prediction")
print("Mean Absolute Error:", round(mae, 2))