"""Train an XGBoost price model on synthetic data and serve a tiny marketplace."""
from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs
import numpy as np, pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

BRANDS = {"Suzuki": 1.8, "Hyundai": 2.4, "Toyota": 3.5}  # base price, million NPR (made up)
rng = np.random.default_rng(42)
n = 2000
df = pd.DataFrame({"brand": rng.choice(list(BRANDS), n), "age": rng.integers(0, 15, n), "km": rng.integers(1000, 150000, n)})
df["price"] = df.brand.map(BRANDS) * 0.9 ** df.age * (1 - df.km / 600000) * rng.normal(1, 0.05, n)

def encode(d):
    out = d[["age", "km"]].copy()
    for b in BRANDS:
        out[b] = (d.brand == b).astype(int)
    return out

Xtr, Xte, ytr, yte = train_test_split(encode(df), df.price, random_state=42)
model = XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05).fit(Xtr, ytr)
pred = model.predict(Xte)
print(f"MAE {mean_absolute_error(yte, pred):.3f}M  R2 {r2_score(yte, pred):.3f}")

listings = []

class Handler(BaseHTTPRequestHandler):
    def page(self, message=""):
        opts = "".join(f"<option>{b}</option>" for b in BRANDS)
        rows = "".join(f"<li>{escape(x)}</li>" for x in listings) or "<li>No listings yet</li>"
        html = (f"<h1>Pre-owned vehicles</h1><form method=post><select name=brand>{opts}</select> "
                "<input name=age type=number min=0 max=14 placeholder='Age (years)' required> "
                "<input name=km type=number min=1000 max=150000 placeholder='Km driven' required> "
                f"<button>Estimate and list</button></form><p>{escape(message)}</p><ul>{rows}</ul>")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(html.encode())

    def do_GET(self):
        self.page()

    def do_POST(self):
        try:
            f = parse_qs(self.rfile.read(int(self.headers["Content-Length"])).decode())
            brand, age, km = f["brand"][0], int(f["age"][0]), int(f["km"][0])
            if brand not in BRANDS or not (0 <= age <= 14 and 1000 <= km <= 150000):
                raise ValueError
        except (KeyError, ValueError):
            return self.page("Please enter valid values.")
        price = model.predict(encode(pd.DataFrame([{"brand": brand, "age": age, "km": km}])))[0]
        listings.append(f"{brand}, {age} years, {km} km: about NPR {price:.2f} million")
        self.page("Listed.")

if __name__ == "__main__":
    print("Open http://localhost:8000")
    HTTPServer(("localhost", 8000), Handler).serve_forever()
