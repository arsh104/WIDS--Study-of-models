# WIDS--Study-of-models

## Week 2 Assignment
## 📊 Dataset Description
The California Housing dataset is derived from the 1990 California census.

### Features
- **longitude** – Longitude of the location  
- **latitude** – Latitude of the location  
- **housing_median_age** – Median age of houses in the block  
- **total_rooms** – Total number of rooms  
- **total_bedrooms** – Total number of bedrooms  
- **population** – Population in the block  
- **households** – Number of households  
- **median_income** – Median income of households  

### Target Variable
- **median_house_value** – Median house price (USD)

---

## ⚙️ Machine Learning Pipeline
A Linear Regression pipeline is used as asked in the question
```python
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

pipeline.fit(X_train, Y_train)
```

### Pipeline Steps
1. **Missing Value Handling**  
 Linear regression cannot handle NaNs so simple imputer replace the NaNs with the median of the data.

2. **Feature Scaling**  
   Ensures coefficients are comparable, required for correct interpretation of coefficient magnitudes

3. **Model Training**  
   Linear Regression is used to learn relationships between features and the target.


## 📈 Data Visualization
Scatter plots are used to analyze relationships between individual features and median house value.  

<img width="669" height="776" alt="Screenshot 2026-01-05 172705" src="https://github.com/user-attachments/assets/0370f7b4-6f5f-4ee0-a024-5c402236ed01" />

- **X-axis:** Longitude  
- **Y-axis:** Latitude  
- **Color intensity:** Median house value  
- **Point size:** Represents population 


<img width="669" height="790" alt="download" src="https://github.com/user-attachments/assets/c63c606c-7453-4954-817a-767f3905df30" />

The features such as latitude and longitude were dropped as they showed **weak linear correlation** with `median_house_value`.


## 📊 Model Evaluation

The trained model is evaluated using standard regression metrics.

```python
Y_pred = pipeline.predict(X_test)

mse = mean_squared_error(Y_test, Y_pred)
mae = mean_absolute_error(Y_test, Y_pred)
r2 = r2_score(Y_test, Y_pred)

print("MSE:", mse)
print("MAE:", mae)
print("R² Score:", r2)
```
### 🔢 Results
- **Mean Squared Error (MSE):** 5,963,976,459  
- **Mean Absolute Error (MAE):** 56,740  
- **R² Score:** 0.545  
- **Adjusted R² Score:** 0.544  
