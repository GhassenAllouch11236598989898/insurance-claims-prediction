import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "insurance.xlsx")
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

RANDOM_STATE = 42
TEST_SIZE = 0.3
OVERSAMPLE_RATIO = 0.8
DEFAULT_THRESHOLD = 0.4

# Features used in model training after feature selection
SELECTED_FEATURES = [
    "year",
    "coverage_period",
    "is_residential",
    "has_garden",
    "structure_type",
    "area_m2",
    "window_count",
    "geo_count",
    "geo_risk_group",
    "is_finished"
]
