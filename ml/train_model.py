import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import TargetEncoder

try:
    from xgboost import XGBRegressor

    HAS_XGB = True
except ImportError:
    HAS_XGB = False

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "crop_yield_90k.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)

CAT_COLS = ["State", "District", "Crop", "Season", "Crop_State", "Crop_District"]
NUM_COLS = ["Crop_Year", "Area"]
DISPLAY_FEATURES = ["State", "District", "Crop", "Season", "Crop_Year", "Area"]


def add_interactions(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Crop_State"] = out["Crop"].astype(str) + "|" + out["State"].astype(str)
    out["Crop_District"] = out["Crop"].astype(str) + "|" + out["District"].astype(str)
    return out


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                TargetEncoder(
                    target_type="continuous",
                    smooth="auto",
                    cv=5,
                    random_state=42,
                ),
                CAT_COLS,
            ),
            ("num", "passthrough", NUM_COLS),
        ]
    )


def save_importance_chart(model, X_test, y_test, out_path: Path, model_name: str):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        sample_n = min(4000, len(X_test))
        sample_idx = np.random.RandomState(42).choice(len(X_test), sample_n, replace=False)
        Xs = X_test.iloc[sample_idx]
        ys = y_test.iloc[sample_idx]

        perm = permutation_importance(
            model,
            Xs,
            ys,
            n_repeats=5,
            random_state=42,
            scoring="r2",
            n_jobs=-1,
        )
        labels = [
            f.replace("_", " + ") if f in ("Crop_State", "Crop_District") else f.replace("_", " ")
            for f in (CAT_COLS + NUM_COLS)
        ]
        order = np.argsort(perm.importances_mean)

        plt.figure(figsize=(8.2, 4.6), dpi=140)
        colors = ["#b0883b" if i == len(order) - 1 else "#153526" for i in range(len(order))]
        plt.barh([labels[i] for i in order], perm.importances_mean[order], color=colors, height=0.62)
        plt.title(f"Permutation Feature Importance ({model_name})", fontsize=12, fontweight="bold", color="#0f241a")
        plt.xlabel("Mean R² Drop When Shuffled", fontsize=10, color="#3a4540")
        plt.grid(axis="x", linestyle="--", alpha=0.35)
        plt.tight_layout()
        plt.savefig(out_path, bbox_inches="tight", facecolor="white")
        plt.close()
        print(f"Saved feature importance chart -> {out_path}")
    except Exception as exc:
        print(f"Skipped chart generation: {exc}")


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    print(f"Loading {DATA_PATH} ...")
    df = pd.read_csv(DATA_PATH)
    df.columns = [c.strip() for c in df.columns]

    needed = ["State", "District", "Crop", "Season", "Crop_Year", "Area", "Yield"]
    df = df.dropna(subset=needed).copy()

    for col in ["State", "District", "Crop", "Season"]:
        df[col] = df[col].astype(str).str.strip()
    df["Crop_Year"] = df["Crop_Year"].astype(int)
    df["Area"] = df["Area"].astype(float)
    df["Yield"] = df["Yield"].astype(float)
    df = df[(df["Area"] > 0) & (df["Yield"] >= 0)].reset_index(drop=True)

    df = add_interactions(df)

    X = df[CAT_COLS + NUM_COLS]
    y = df["Yield"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Rows: {len(df):,} total | {len(X_train):,} train | {len(X_test):,} test")

    candidates = {
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=350,
            learning_rate=0.06,
            max_leaf_nodes=63,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=42,
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=100,
            max_depth=22,
            min_samples_leaf=4,
            n_jobs=-1,
            random_state=42,
        ),
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=100,
            max_depth=22,
            min_samples_leaf=4,
            n_jobs=-1,
            random_state=42,
        ),
    }

    if HAS_XGB:
        candidates["XGBoost"] = XGBRegressor(
            n_estimators=350,
            learning_rate=0.06,
            max_depth=7,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.5,
            n_jobs=-1,
            random_state=42,
            verbosity=0,
        )

    results = []
    trained_pipelines = {}

    for name, estimator in candidates.items():
        t0 = time.time()
        pipe = Pipeline(
            steps=[
                ("preprocessor", make_preprocessor()),
                ("regressor", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        preds = np.clip(pipe.predict(X_test), 0.0, None)

        r2 = float(r2_score(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mae = float(mean_absolute_error(y_test, preds))
        elapsed = time.time() - t0

        results.append(
            {
                "model": name,
                "r2": round(r2, 4),
                "rmse": round(rmse, 4),
                "mae": round(mae, 4),
                "train_sec": round(elapsed, 2),
            }
        )
        trained_pipelines[name] = pipe
        print(
            f"  {name:<22} R²={r2:.4f} | RMSE={rmse:.4f} | MAE={mae:.4f} | {elapsed:.1f}s"
        )

    results.sort(key=lambda r: (-r["r2"], r["rmse"]))
    best_name = results[0]["model"]
    best_pipe = trained_pipelines[best_name]

    model_path = ARTIFACTS_DIR / "best_model.joblib"
    joblib.dump(best_pipe, model_path, compress=3)
    size_mb = model_path.stat().st_size / (1024 * 1024)
    print(f"\nBest model: {best_name} (R²={results[0]['r2']}) | Saved {size_mb:.2f} MB -> {model_path}")

    save_importance_chart(best_pipe, X_test, y_test, ARTIFACTS_DIR / "feature_importance.png", best_name)

    state_districts = (
        df.groupby("State")["District"]
        .apply(lambda s: sorted(s.unique().tolist()))
        .to_dict()
    )

    crop_benchmarks = {}
    for crop, grp in df.groupby("Crop"):
        crop_benchmarks[crop] = {
            "mean": round(float(grp["Yield"].mean()), 2),
            "median": round(float(grp["Yield"].median()), 2),
            "p75": round(float(grp["Yield"].quantile(0.75)), 2),
            "count": int(len(grp)),
            "seasons": sorted(grp["Season"].unique().tolist()),
        }

    metadata = {
        "dataset_name": "India Agriculture Crop Production (2014–2020, Hectare/Tonnes)",
        "rows_total": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "year_min": int(df["Crop_Year"].min()),
        "year_max": int(df["Crop_Year"].max()),
        "target_unit": "Tonnes / Hectare",
        "features": DISPLAY_FEATURES,
        "best_model": best_name,
        "model_size_mb": round(size_mb, 2),
        "metrics": results,
        "categories": {
            "State": sorted(df["State"].unique().tolist()),
            "District": sorted(df["District"].unique().tolist()),
            "Crop": sorted(df["Crop"].unique().tolist()),
            "Season": sorted(df["Season"].unique().tolist()),
        },
        "state_districts": state_districts,
        "crop_benchmarks": crop_benchmarks,
    }

    meta_path = ARTIFACTS_DIR / "metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata -> {meta_path}")


if __name__ == "__main__":
    main()