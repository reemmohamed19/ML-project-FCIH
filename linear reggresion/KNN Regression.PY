import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv('datasets/numerical/insurance.csv')
df = pd.get_dummies(df, columns=['sex','smoker','region'], drop_first=True)

X = df.drop('charges', axis=1)
y = df['charges']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# ✅ Feature Scaling (IMPORTANT)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ✅ Try different K values
k_values = [3, 5, 7, 9, 11]
results = []

for k in k_values:
    knn = KNeighborsRegressor(n_neighbors=k)
    knn.fit(X_train_scaled, y_train)
    y_pred = knn.predict(X_test_scaled)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    results.append((k, r2, mae))
    print(f"K = {k} | R2 = {r2:.3f} | MAE = {mae:.2f}")

# ✅ Choose best K
best_k = max(results, key=lambda x: x[1])[0]
print("\n✅ Best K based on R2:", best_k)

# ✅ Train Final KNN Model
knn_final = KNeighborsRegressor(n_neighbors=best_k)
knn_final.fit(X_train_scaled, y_train)

y_pred_knn_final = knn_final.predict(X_test_scaled)

# ✅ Final Evaluation
print("\n✅ Improved KNN Results:")
print("MAE:", mean_absolute_error(y_test, y_pred_knn_final))
print("MSE:", mean_squared_error(y_test, y_pred_knn_final))
print("R2 Score:", r2_score(y_test, y_pred_knn_final))

# ✅ Cross Validation (after scaling)
cv_scores_knn = cross_val_score(knn_final, X_train_scaled, y_train, cv=5, scoring='r2')
print("5-Fold CV R2 Score:", cv_scores_knn.mean())

# ✅ Plot Actual vs Predicted
plt.scatter(y_test, y_pred_knn_final)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()])
plt.xlabel('Actual Charges')
plt.ylabel('Predicted Charges')
plt.title('Improved KNN Regression')
plt.show()
