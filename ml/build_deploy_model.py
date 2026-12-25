import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import TargetEncoder

BASE_DIR = Path(__file__).resolve().parent.parent
df = pd.read_csv(BASE_DIR / "data" / "crop_yield_90k.csv")
df.columns = [c.strip() for c in df.columns]
df = df.dropna(
    subset=["State", "District", "Crop", "Season", "Crop_Year", "Area", "Yield"]
).copy()

for col in ["State", "District", "Crop", "Season"]:
    df[col] = df[col].astype(str).str.strip()

df["Crop_Year"] = df["Crop_Year"].astype(int)
df["Area"] = df["Area"].astype(float)
df["Yield"] = df["Yield"].astype(float)
df["Crop_State"] = df["Crop"] + "|" + df["State"]
df["Crop_District"] = df["Crop"] + "|" + df["District"]
df = df[(df["Area"] > 0) & (df["Yield"] >= 0)].reset_index(drop=True)

cat_cols = ["State", "District", "Crop", "Season", "Crop_State", "Crop_District"]
num_cols = ["Crop_Year", "Area"]

X_train, X_test, y_train, y_test = train_test_split(
    df[cat_cols + num_cols], df["Yield"], test_size=0.2, random_state=42
)

pipe = Pipeline(
    [
        (
            "preprocessor",
            ColumnTransformer(
                [
                    (
                        "cat",
                        TargetEncoder(
                            target_type="continuous",
                            smooth="auto",
                            cv=5,
                            random_state=42,
                        ),
                        cat_cols,
                    ),
                    ("num", "passthrough", num_cols),
                ]
            ),
        ),
        (
            "regressor",
            HistGradientBoostingRegressor(
                max_iter=350,
                learning_rate=0.06,
                max_leaf_nodes=63,
                min_samples_leaf=20,
                l2_regularization=1.0,
                random_state=42,
            ),
        ),
    ]
)

pipe.fit(X_train, y_train)
preds = np.clip(pipe.predict(X_test), 0.0, None)

out_path = BASE_DIR / "artifacts" / "best_model.joblib"
joblib.dump(pipe, out_path, compress=3)
size_mb = out_path.stat().st_size / (1024 * 1024)

r2 = r2_score(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
mae = mean_absolute_error(y_test, preds)
print(
    f"Saved HistGradientBoosting ({size_mb:.2f} MB) | "
    f"R²={r2:.4f} | RMSE={rmse:.4f} | MAE={mae:.4f}"
)

meta_path = BASE_DIR / "artifacts" / "metadata.json"
meta = json.loads(meta_path.read_text(encoding="utf-8"))
meta["best_model"] = "HistGradientBoosting"
meta["model_size_mb"] = round(size_mb, 2)
meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("Updated metadata.json")