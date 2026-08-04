import pandas as pd
import numpy as np
from sklearn.preprocessing import QuantileTransformer, KBinsDiscretizer

def load_raw_data(data_path: str):
    """
    Load train and test datasets from Excel file.
    """
    excel_file = pd.ExcelFile(data_path)
    train_df = pd.read_excel(excel_file, sheet_name=0)
    test_df = pd.read_excel(excel_file, sheet_name=1)
    return train_df, test_df

def clean_data(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """
    Clean train and test datasets: drop empty rows/duplicates, impute missing values,
    process window_count, transform skewed area_m2 feature, and discretize construction year.
    """
    train = train_df.copy()
    test = test_df.copy()

    # Drop empty rows and train duplicates
    train = train.dropna(how="all").drop_duplicates()
    test = test.dropna(how="all")

    # Drop policy_id if present
    for df in [train, test]:
        if "policy_id" in df.columns:
            df.drop(columns=["policy_id"], inplace=True)
        if "risk_score" in df.columns:
            df.drop(columns=["risk_score"], inplace=True)

    # Clean target 'claim' in train
    if "claim" in train.columns:
        train = train.dropna(subset=["claim"]).copy()
        def map_claim(val):
            val_str = str(val).strip().lower()
            if val_str in ["1", "1.0", "oui", "vrai", "yes", "true"]:
                return 1
            elif val_str in ["0", "0.0", "non", "faux", "no", "false"]:
                return 0
            else:
                return np.nan
        train["claim"] = train["claim"].apply(map_claim)
        train = train.dropna(subset=["claim"]).copy()
        train["claim"] = train["claim"].astype(int)

    # Impute missing Geo_Code
    geo_mode = train["Geo_Code"].mode()[0] if "Geo_Code" in train.columns and not train["Geo_Code"].mode().empty else "Unknown"
    train["Geo_Code"] = train["Geo_Code"].fillna(geo_mode)
    test["Geo_Code"] = test["Geo_Code"].fillna(geo_mode)

    # Impute missing has_garden
    garden_mode = train["has_garden"].mode()[0] if "has_garden" in train.columns else 0
    train["has_garden"] = train["has_garden"].fillna(garden_mode)
    test["has_garden"] = test["has_garden"].fillna(garden_mode)

    # Clean window_count
    for df in [train, test]:
        if "window_count" in df.columns:
            df["window_count"] = pd.to_numeric(df["window_count"], errors="coerce")
            median_win = train["window_count"].median()
            df["window_count"] = df["window_count"].fillna(median_win).astype(int)

    # Handle area_m2
    if "area_m2" in train.columns:
        area_median = train["area_m2"].median()
        train["area_m2"] = train["area_m2"].fillna(area_median)
        test["area_m2"] = test["area_m2"].fillna(area_median)

        qt = QuantileTransformer(output_distribution="normal", random_state=42)
        train["area_m2"] = qt.fit_transform(train[["area_m2"]])
        test["area_m2"] = qt.transform(test[["area_m2"]])

    # Discretize year feature
    if "year" in train.columns:
        year_median = train["year"].median()
        train["year"] = train["year"].fillna(year_median)
        test["year"] = test["year"].fillna(year_median)

        kbd = KBinsDiscretizer(n_bins=5, encode="ordinal", strategy="quantile")
        train["year"] = kbd.fit_transform(train[["year"]])
        test["year"] = kbd.transform(test[["year"]])

    # Fill any remaining missing values in numeric columns
    num_cols = train.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        if col != "claim":
            med = train[col].median()
            train[col] = train[col].fillna(med)
            if col in test.columns:
                test[col] = test[col].fillna(med)

    return train, test
