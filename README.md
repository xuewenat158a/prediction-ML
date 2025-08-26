# J & CTOD Prediction — Streamlit App

A Streamlit app to train a multi-target RandomForest and predict J & CTOD values.
Supports free-form inputs and grid combinations.

## Features
- Sour region (categorical)
- pH (numeric)
- ppH2S(bara) (numeric)
- Test Pressure(bara) (numeric)
- K-rate (numeric)
- a/w (numeric)
- Geometry (categorical)
- Notch Location (categorical)
- CI (categorical)

## Targets
J0, J0.2, Jmax, CTOD0, CTOD0.2, CTOD0.5, CTODmax

## Deploy on Streamlit Community Cloud
1. Create a new GitHub repo and add `app.py` and `requirements.txt` to the root.
2. Go to https://share.streamlit.io (Streamlit Community Cloud) and click **Deploy an app**.
3. Select your repo, branch, and `app.py` as the entry point.
4. Upload an Excel file with the required columns in the sidebar and you’re good to go.
