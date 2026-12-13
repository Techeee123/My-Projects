"""Small ETL and forecasting pipeline: clean daily sales, store in SQLite, forecast."""
import sqlite3
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# extract (synthetic, with deliberate duplicates and missing values)
rng = np.random.default_rng(42)
dates = pd.date_range("2025-01-01", periods=365)
sales = 200 + np.arange(365) * 0.3 + 40 * (dates.dayofweek == 5) + rng.normal(0, 10, 365)
raw = pd.DataFrame({"date": dates, "sales": sales})
raw.loc[::50, "sales"] = np.nan
raw = pd.concat([raw, raw.head(10)])
# transform
df = raw.drop_duplicates("date").sort_values("date")
df["sales"] = df.sales.interpolate().bfill()
# load
with sqlite3.connect("sales.db") as con:
    df.to_sql("daily_sales", con, if_exists="replace", index=False)
# forecast the last 30 days from the earlier ones
X = pd.DataFrame({"t": np.arange(len(df)), "saturday": (df.date.dt.dayofweek == 5).astype(int).values})
model = LinearRegression().fit(X[:-30], df.sales[:-30])
pred = model.predict(X[-30:])
print("MAE:", round(mean_absolute_error(df.sales[-30:], pred), 2))
plt.plot(df.date, df.sales, label="actual")
plt.plot(df.date[-30:], pred, label="forecast")
plt.legend(); plt.xticks(rotation=45); plt.tight_layout(); plt.savefig("forecast.png")
