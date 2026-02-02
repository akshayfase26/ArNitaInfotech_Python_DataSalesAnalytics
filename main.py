import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Set up plotting style
sns.set(style="whitegrid")

# Step 1: Generate Sample Sales Data
# In a real project, load from a CSV: df = pd.read_csv('sales_data.csv')
np.random.seed(42)  # For reproducible results
dates = pd.date_range(start='2020-01-01', periods=100, freq='ME')  # 100 months (updated freq)
# Simulate sales: base trend + seasonal variation + noise
trend = np.linspace(1000, 2000, 100)  # Increasing trend
seasonal = 200 * np.sin(2 * np.pi * np.arange(100) / 12)  # Monthly seasonality
noise = np.random.normal(0, 100, 100)  # Random noise
sales = trend + seasonal + noise

df = pd.DataFrame({'Date': dates, 'Sales': sales})
df.set_index('Date', inplace=True)

# Step 2: Data Analysis
print("=== Sales Data Analysis ===")
print(f"Total records: {len(df)}")
print(f"Mean Sales: {df['Sales'].mean():.2f}")
print(f"Median Sales: {df['Sales'].median():.2f}")
print(f"Standard Deviation: {df['Sales'].std():.2f}")
print(f"Min Sales: {df['Sales'].min():.2f}, Max Sales: {df['Sales'].max():.2f}")

# Plot sales over time
plt.figure(figsize=(12, 6))
plt.plot(df.index, df['Sales'], label='Sales')
plt.title('Monthly Sales Over Time')
plt.xlabel('Date')
plt.ylabel('Sales ($)')
plt.legend()
plt.show()

# Correlation heatmap (if you had more features, e.g., add columns like 'Marketing_Spend')
# For now, just show sales autocorrelation
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Matrix')
plt.show()

# Step 3: Forecasting with Linear Regression
# Prepare data for forecasting: Use time index as feature
df['Time'] = np.arange(len(df))  # Numeric time index
X = df[['Time']]  # Feature: time
y = df['Sales']   # Target: sales

# Split into train/test (last 12 months for testing)
train_size = len(df) - 12
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# Train linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict on test set
y_pred = model.predict(X_test)

# Forecast next 12 months
future_times = np.arange(len(df), len(df) + 12).reshape(-1, 1)
future_sales = model.predict(future_times)
future_dates = pd.date_range(start=df.index[-1] + pd.offsets.MonthBegin(1), periods=12, freq='ME')  # Updated freq

print("\n=== Forecasting Results ===")
print(f"Model MSE on test set: {mean_squared_error(y_test, y_pred):.2f}")
print("Forecasted Sales for Next 12 Months:")
for date, sales in zip(future_dates, future_sales):
    print(f"{date.strftime('%Y-%m')}: {sales:.2f}")

# Plot actual vs. predicted and forecast
plt.figure(figsize=(12, 6))
plt.plot(df.index, df['Sales'], label='Actual Sales')
plt.plot(df.index[train_size:], y_pred, label='Predicted Sales (Test)', linestyle='--')
plt.plot(future_dates, future_sales, label='Forecasted Sales', linestyle='--', color='red')
plt.title('Sales Forecasting with Linear Regression')
plt.xlabel('Date')
plt.ylabel('Sales ($)')
plt.legend()
plt.show()

# Optional: Save results to CSV
df.to_csv('sales_analysis_results.csv')
print("\nAnalysis results saved to 'sales_analysis_results.csv'")