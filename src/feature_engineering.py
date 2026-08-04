import pandas as pd
import numpy as np

def engineer_features(train_clean: pd.DataFrame, test_clean: pd.DataFrame):
    """
    Perform feature engineering: calculate geographic risk statistics, create binary indicators,
    and encode categorical variables.
    """
    train = train_clean.copy()
    test = test_clean.copy()

    # 1. Geographic Features
    if "Geo_Code" in train.columns and "claim" in train.columns:
        geo_stats = train.groupby("Geo_Code").agg(
            geo_count=("claim", "count"),
            geo_claim_rate=("claim", "mean")
        ).reset_index()

        # Risk group discretization
        try:
            geo_stats["geo_risk_group"] = pd.qcut(
                geo_stats["geo_claim_rate"],
                q=4,
                labels=[0, 1, 2, 3],
                duplicates="drop"
            ).astype(int)
        except Exception:
            geo_stats["geo_risk_group"] = 0

        # Global fallbacks
        global_count_median = geo_stats["geo_count"].median()
        global_risk_default = 0

        # Merge stats
        train = train.merge(geo_stats, on="Geo_Code", how="left")
        test = test.merge(geo_stats, on="Geo_Code", how="left")

        train["geo_count"] = train["geo_count"].fillna(global_count_median)
        train["geo_risk_group"] = train["geo_risk_group"].fillna(global_risk_default).astype(int)

        test["geo_count"] = test["geo_count"].fillna(global_count_median)
        test["geo_risk_group"] = test["geo_risk_group"].fillna(global_risk_default).astype(int)

    # 2. Structural Finished / Fenced split
    for df in [train, test]:
        if "is_finished_and_fenced" in df.columns:
            df["is_finished"] = df["is_finished_and_fenced"].apply(
                lambda x: 1 if str(x).lower().startswith("f") or str(x) == "1" else 0
            )
        elif "is_finished" not in df.columns:
            df["is_finished"] = 1

    # 3. Categorical Encodings
    for df in [train, test]:
        if "has_garden" in df.columns:
            df["has_garden"] = df["has_garden"].apply(lambda x: 1 if str(x).strip().lower() in ["vrai", "true", "1", "yes"] else 0)
        
        if "structure_type" in df.columns:
            struct_map = {"Frame": 1, "Semi-Reinforced": 2, "Reinforced Concrete": 3}
            df["structure_type"] = df["structure_type"].map(struct_map).fillna(0).astype(int)

        if "is_residential" in df.columns:
            df["is_residential"] = df["is_residential"].apply(lambda x: 1 if str(x).strip().lower() in ["vrai", "true", "1", "yes"] else 0)

        if "coverage_period" in df.columns:
            df["coverage_period"] = pd.to_numeric(df["coverage_period"], errors="coerce").fillna(0)

    # Final safety fill for all numeric columns
    for col in train.columns:
        if train[col].dtype in [np.float64, np.int64, float, int] and col != "claim":
            med = train[col].median()
            train[col] = train[col].fillna(med)
            if col in test.columns:
                test[col] = test[col].fillna(med)

    return train, test
