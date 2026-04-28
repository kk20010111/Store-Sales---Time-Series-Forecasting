# Store-Sales---Time-Series-Forecasting

# Advanced Time Series Forecasting: Ridge Regression & Interactive Visualization

An advanced approach to time series forecasting designed to handle trends, weekly seasonality, and recent memory in sales data. This project goes beyond basic OLS regression by implementing robust feature engineering, scaling, and L2 regularization within a strictly ordered machine learning pipeline.

## 🚀 Key Features

* **Advanced Feature Engineering:** * Extracted time-step dummy variables to capture overall trends.
  * Implemented multi-order lag features (`Lag_1` and `Lag_7`) to capture short-term memory and weekly seasonality.
  * Calculated 7-day rolling means to smooth out noise and capture recent performance trends.
* **Strict Data Leakage Prevention:** Carefully applied `.shift(1)` to rolling window statistics to ensure models are trained strictly on historical data without looking into the future.
* **Robust Modeling Pipeline:** Constructed a `scikit-learn` pipeline integrating `StandardScaler` and `Ridge Regression` (L2 Regularization) to effectively manage multicollinearity among the engineered lag features and prevent overfitting.
* **Interactive Business Dashboards:** Built scalable, interactive dashboards using `Plotly`. Includes unified hover templates, time-series line charts (Actual vs. Predicted), and scatter plots with a perfect prediction baseline for intuitive residual analysis.

## 🛠️ Technology Stack

* **Language:** Python 3.x
* **Data Manipulation:** Pandas, NumPy
* **Machine Learning:** Scikit-Learn (`Ridge`, `StandardScaler`, `Pipeline`, `metrics`)
* **Visualization:** Plotly (`graph_objects`, `subplots`)

## 📊 Methodology

### 1. The Mathematical Approach
The baseline linear model ($y = wx + b$) is upgraded to a multiple regression model incorporating temporal memory:
$$y_t = \beta_0 + \beta_1 t + \beta_2 y_{t-1} + \beta_3 y_{t-7} + \beta_4 MA_{(t-1, 7)} + \epsilon_t$$

### 2. Evaluation Metrics
The model's performance is quantified using:
* **RMSE (Root Mean Squared Error):** Provides the error magnitude in the original unit (sales).
* **R-squared ($R^2$):** Measures the proportion of the variance in the dependent variable that is predictable from the features. *(Achieved an $R^2$ of ~0.87 on simulated data).*

## 💻 Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/yourusername/advanced-time-series-forecasting.git](https://github.com/yourusername/advanced-time-series-forecasting.git)
   cd advanced-time-series-forecasting
