import numpy as np
import pandas as pd

df = pd.read_csv("data/raw_dataset.csv")
df = df.drop(columns=[c for c in df.columns if str(c).startswith("Unnamed:")])
df.columns = [c.strip() for c in df.columns]

print("Raw shape:", df.shape)
print("Columns:", list(df.columns))
print("\nSample rows:")
print(df.head(3).to_string())

# Trim whitespace while keeping true NaN values intact
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].where(df[col].isna(), df[col].astype(str).str.strip())
    df[col] = df[col].replace({"": np.nan, "nan": np.nan, "None": np.nan})

print("\nMissing values before cleaning:\n", df.isna().sum())

# Inspect unit columns if present so Tonnes aren't mixed with Nuts/Bales
for ucol in ["Area Units", "Production Units"]:
    if ucol in df.columns:
        print(f"\n{ucol} counts:")
        print(df[ucol].value_counts(dropna=False).head(10))

if "Area Units" in df.columns:
    df = df[df["Area Units"].str.lower().str.contains("hectare", na=False)]
if "Production Units" in df.columns:
    df = df[df["Production Units"].str.lower().str.contains("tonne", na=False)]

# Extract 4-digit numeric year (handles values like "2001-02" or 2001)
year_col = next((c for c in ["Crop_Year", "Year"] if c in df.columns), None)
if year_col:
    df["Crop_Year"] = pd.to_numeric(
        df[year_col].astype(str).str.extract(r"(\d{4})")[0], errors="coerce"
    )
    if year_col != "Crop_Year":
        df = df.drop(columns=[year_col])

# Ensure numeric fields are valid
for num_col in ["Area", "Production", "Yield"]:
    if num_col in df.columns:
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

if "Area" in df.columns:
    df = df[df["Area"] > 0]
if "Production" in df.columns:
    df = df[df["Production"] >= 0]

# Compute or backfill Yield = Production / Area
if "Yield" not in df.columns and {"Production", "Area"}.issubset(df.columns):
    df["Yield"] = df["Production"] / df["Area"]
elif {"Yield", "Production", "Area"}.issubset(df.columns):
    missing_y = df["Yield"].isna()
    df.loc[missing_y, "Yield"] = df.loc[missing_y, "Production"] / df.loc[missing_y, "Area"]

df = df.dropna().drop_duplicates()

# Trim extreme data-entry spikes above the 99.5th percentile
if "Yield" in df.columns:
    cap = df["Yield"].quantile(0.995)
    df = df[(df["Yield"] >= 0) & (df["Yield"] <= cap)]

print("\nClean usable rows:", len(df))

TARGET = 90000
if len(df) > TARGET:
    if "Crop_Year" in df.columns:
        df_90k = df.sort_values("Crop_Year", ascending=False).head(TARGET).copy()
        print("Year range (90k):", int(df_90k["Crop_Year"].min()), "to", int(df_90k["Crop_Year"].max()))
    else:
        df_90k = df.sample(n=TARGET, random_state=42).copy()
else:
    df_90k = df.copy()

df_90k.to_csv("data/crop_yield_90k.csv", index=False)
print(f"\nSaved {len(df_90k)} rows to data/crop_yield_90k.csv")

for cat in ["State", "State_Name", "District", "District_Name", "Crop", "Season"]:
    if cat in df_90k.columns:
        print(f"Unique {cat}: {df_90k[cat].nunique()}")
if "Yield" in df_90k.columns:
    print("\nYield summary:\n", df_90k["Yield"].describe())