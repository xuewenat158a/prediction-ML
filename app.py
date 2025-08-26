
import streamlit as st
import pandas as pd
import numpy as np
from io import BytesIO
from itertools import product

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

# ----------------------
# App layout
# ----------------------
st.set_page_config(page_title="J & CTOD Prediction (New Features + Combinations)", layout="wide")
st.title("🔧 J & CTOD Prediction — New Feature Set + Combo Inputs")

st.markdown(
    """
This app supports **free-form inputs** and **grid combinations** to generate predictions for many new scenarios at once.

**Features**
- Sour region (categorical)
- pH (numeric)
- ppH2S(bara) (numeric)
- Test Pressure(bara) (numeric)
- K-rate (numeric)
- a/w (numeric)
- Geometry (categorical)
- Notch Location (categorical)
- CI (categorical: accepts 0/1 or strings)

**Targets**
`J0, J0.2, Jmax, CTOD0, CTOD0.2, CTOD0.5, CTODmax`
"""
)

# ----------------------
# Schema
# ----------------------
ALL_FEATURES = [
    "Sour region", "pH", "ppH2S(bara)", "Test Pressure(bara)",
    "K-rate", "a/w", "Geometry", "Notch Location", "CI"
]

TARGETS = ["J0", "J0.2", "Jmax", "CTOD0", "CTOD0.2", "CTOD0.5", "CTODmax"]

NUMERIC_FEATURES = ["pH", "ppH2S(bara)", "Test Pressure(bara)", "K-rate", "a/w"]
CATEGORICAL_FEATURES = ["Sour region", "Geometry", "Notch Location", "CI"]

# ----------------------
# Upload
# ----------------------
uploaded_file = st.sidebar.file_uploader("📤 Upload Excel file (.xlsx)", type=["xlsx"])

@st.cache_data(show_spinner=True)
def load_excel(file):
    return pd.read_excel(file)

def coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Coerce numeric features & targets
    for col in [c for c in NUMERIC_FEATURES + TARGETS if c in df.columns]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # Categorical to string; CI may be 0/1 so cast to string safely
    for col in [c for c in CATEGORICAL_FEATURES if c in df.columns]:
        df[col] = df[col].astype("string").fillna("Unknown")
    return df

if uploaded_file is None:
    st.info("Upload an Excel file to begin.")
    st.stop()

df_raw = load_excel(uploaded_file)
df = coerce_types(df_raw)

# Column checks
missing_features = [c for c in ALL_FEATURES if c not in df.columns]
available_targets = [t for t in TARGETS if t in df.columns]

with st.expander("🔎 Column checks (click to expand)"):
    st.write("**Missing features:**", missing_features if missing_features else "None ✅")
    st.write("**Available targets in your file:**", available_targets if available_targets else "None")

if missing_features:
    st.error("Your file is missing required feature columns: " + ", ".join(missing_features))
    st.stop()

if not available_targets:
    st.error("No target columns found. Please include at least one of: " + ", ".join(TARGETS))
    st.stop()

# Model data
df_model = df[ALL_FEATURES + available_targets].dropna(subset=ALL_FEATURES + available_targets, how="any")
if df_model.empty:
    st.error("After dropping rows with missing values, no data remained. Please clean your dataset.")
    st.stop()

X = df_model[ALL_FEATURES]
y = df_model[available_targets]

# ----------------------
# Pipeline
# ----------------------
numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown="ignore")

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, [c for c in NUMERIC_FEATURES if c in X.columns]),
        ("cat", categorical_transformer, [c for c in CATEGORICAL_FEATURES if c in X.columns]),
    ]
)

rf = RandomForestRegressor(
    n_estimators=700,
    random_state=42,
    n_jobs=-1,
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", MultiOutputRegressor(rf, n_jobs=-1)),
    ]
)

# ----------------------
# Train/validation
# ----------------------
st.sidebar.markdown("### Training settings")
test_size = st.sidebar.slider("Validation size", 0.1, 0.4, 0.2, 0.05)
random_state = st.sidebar.number_input("Random seed", value=42, step=1)

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=random_state
)

model.fit(X_train, y_train)
st.success(f"Model trained on {len(X_train)} rows; validated on {len(X_test)} rows.")

# Metrics
from sklearn.metrics import r2_score, mean_absolute_error
y_pred = model.predict(X_test)
metrics_df = pd.DataFrame(
    {
        "Target": available_targets,
        "R2": [r2_score(y_test.iloc[:, i], y_pred[:, i]) for i in range(len(available_targets))],
        "MAE": [mean_absolute_error(y_test.iloc[:, i], y_pred[:, i]) for i in range(len(available_targets))],
    }
)
st.subheader("📈 Validation metrics")
st.dataframe(metrics_df, use_container_width=True)

# ----------------------
# Input modes
# ----------------------
st.subheader("🔮 Predict J & CTOD")

mode = st.radio(
    "Choose input mode",
    ["Pick from dataset options (single)", "Free-form new values (single)", "Grid of combinations (batch)"],
    horizontal=True
)

def parse_num_list(s):
    if not s.strip():
        return []
    parts = [p for chunk in s.split(';') for p in chunk.split(',')]
    vals = []
    for p in parts:
        try:
            vals.append(float(p.strip()))
        except:
            pass
    return vals

def parse_str_list(s):
    if not s.strip():
        return []
    parts = [p.strip() for chunk in s.split(';') for p in chunk.split(',')]
    return [p for p in parts if p != ""]

if mode == "Pick from dataset options (single)":
    with st.form("predict_from_dataset"):
        cols = st.columns(3)
        input_data = {}

        for i, col in enumerate([c for c in NUMERIC_FEATURES if c in X.columns]):
            series = pd.to_numeric(X[col], errors="coerce")
            default_val = float(np.nanmedian(series.values)) if series.notna().any() else 0.0
            with cols[i % 3]:
                input_data[col] = st.number_input(col, value=default_val)

        for i, col in enumerate([c for c in CATEGORICAL_FEATURES if c in X.columns]):
            options = sorted(list(pd.Series(X[col]).dropna().astype("string").unique()))
            with cols[i % 3]:
                input_data[col] = st.selectbox(col, options=options, index=0 if options else None)

        submitted = st.form_submit_button("Predict")

    if submitted:
        input_df = pd.DataFrame([input_data])
        pred = pd.DataFrame(model.predict(input_df), columns=available_targets)
        st.write("### Predicted values")
        st.dataframe(pred, use_container_width=True)
        st.download_button("⬇️ Download prediction (.csv)", pred.to_csv(index=False).encode("utf-8"), "prediction.csv", "text/csv")

elif mode == "Free-form new values (single)":
    with st.form("predict_free_form"):
        cols = st.columns(3)
        input_data = {}

        for i, col in enumerate([c for c in NUMERIC_FEATURES if c in X.columns]):
            with cols[i % 3]:
                input_data[col] = st.number_input(col, value=0.0, format="%.6f")

        for i, col in enumerate([c for c in CATEGORICAL_FEATURES if c in X.columns]):
            with cols[i % 3]:
                input_data[col] = st.text_input(col, value="NewValue")

        submitted = st.form_submit_button("Predict")

    if submitted:
        input_df = pd.DataFrame([input_data])
        pred = pd.DataFrame(model.predict(input_df), columns=available_targets)
        st.write("### Predicted values (free-form)")
        st.dataframe(pred, use_container_width=True)
        st.download_button("⬇️ Download prediction (.csv)", pred.to_csv(index=False).encode("utf-8"), "prediction.csv", "text/csv")

else:
    st.markdown("Enter **multiple values** per feature to generate a Cartesian product of combinations.")

    with st.form("predict_grid"):
        cols = st.columns(3)
        num_lists = {}
        cat_lists = {}

        for i, col in enumerate([c for c in NUMERIC_FEATURES if c in X.columns]):
            with cols[i % 3]:
                s = st.text_input(f"{col} values (comma/semicolon separated)", placeholder="e.g. 3.5, 4.0, 4.5")
                num_lists[col] = parse_num_list(s)

        for i, col in enumerate([c for c in CATEGORICAL_FEATURES if c in X.columns]):
            with cols[i % 3]:
                s = st.text_input(f"{col} values (comma/semicolon separated)", placeholder="e.g. RegionA, RegionB")
                cat_lists[col] = parse_str_list(s)

        submitted = st.form_submit_button("Generate & Predict")

    if submitted:
        def ensure_list(vals, default):
            return vals if len(vals) > 0 else [default]

        defaults = {}
        for col in NUMERIC_FEATURES:
            if col in X.columns:
                series = pd.to_numeric(X[col], errors="coerce")
                defaults[col] = float(np.nanmedian(series.values)) if series.notna().any() else 0.0
        for col in CATEGORICAL_FEATURES:
            if col in X.columns:
                uniq = list(pd.Series(X[col]).dropna().astype("string").unique())
                defaults[col] = uniq[0] if len(uniq) > 0 else "Unknown"

        grids = []
        num_cols_present = [c for c in NUMERIC_FEATURES if c in X.columns]
        cat_cols_present = [c for c in CATEGORICAL_FEATURES if c in X.columns]

        from itertools import product
        num_lists_filled = [ensure_list(num_lists[c], defaults[c]) for c in num_cols_present]
        cat_lists_filled = [ensure_list(cat_lists[c], defaults[c]) for c in cat_cols_present]

        for combo in product(*num_lists_filled, *cat_lists_filled):
            row = {}
            idx = 0
            for c in num_cols_present:
                row[c] = combo[idx]; idx += 1
            for c in cat_cols_present:
                row[c] = combo[idx]; idx += 1
            grids.append(row)

        grid_df = pd.DataFrame(grids)

        st.write(f"Generated **{len(grid_df)}** combinations.")
        st.dataframe(grid_df.head(50), use_container_width=True)

        preds = pd.DataFrame(model.predict(grid_df), columns=available_targets)
        out = pd.concat([grid_df.reset_index(drop=True), preds], axis=1)

        st.write("### Predictions for combinations (preview)")
        st.dataframe(out.head(100), use_container_width=True)

        csv = out.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download combinations + predictions (.csv)", csv, "combo_predictions.csv", "text/csv")

        towrite = BytesIO()
        with pd.ExcelWriter(towrite, engine="xlsxwriter") as writer:
            out.to_excel(writer, index=False, sheet_name="Predictions")
        towrite.seek(0)
        st.download_button(
            "⬇️ Download combinations + predictions (.xlsx)",
            data=towrite,
            file_name="combo_predictions.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

# ----------------------
# Feature importance
# ----------------------
st.subheader("🧠 Feature importance (per target)")

onehot: OneHotEncoder = model.named_steps["preprocessor"].named_transformers_["cat"]
cat_cols = [c for c in CATEGORICAL_FEATURES if c in X.columns]
num_cols = [c for c in NUMERIC_FEATURES if c in X.columns]

if onehot is not None and hasattr(onehot, "get_feature_names_out"):
    onehot_names = list(onehot.get_feature_names_out(cat_cols))
else:
    onehot_names = []

all_feature_names = list(num_cols) + onehot_names

target_choice = st.selectbox("Select a target to inspect", available_targets)
tid = available_targets.index(target_choice)

rf_estimator: RandomForestRegressor = model.named_steps["regressor"].estimators_[tid]
importances = rf_estimator.feature_importances_
order = np.argsort(importances)[::-1]

top_k = st.slider("Show top N features", min_value=5, max_value=min(30, len(all_feature_names)), value=min(15, len(all_feature_names)))
fi_df = pd.DataFrame({
    "Feature": [all_feature_names[i] for i in order[:top_k]],
    "Importance": importances[order[:top_k]],
})
st.bar_chart(fi_df.set_index("Feature"))
st.caption("Importances come from the RandomForest for the selected target in the multi-output model.")
