import pandas as pd
import numpy as np
import joblib
from keras.models import load_model


def generate_submission_predictions(
    template_path,
    output_path,
    X_columns,
    landsat_path="landsat_features_validation.csv",
    climate_path="terraclimate_features_validation.csv"
):

    scaler_X      = joblib.load("models/scaler_X.pkl")
    scaler_y_alk  = joblib.load("models/scaler_y_alk.pkl")
    scaler_y_con  = joblib.load("models/scaler_y_con.pkl")
    scaler_y_phos = joblib.load("models/scaler_y_phos.pkl")
    medians       = joblib.load("models/train_feature_medians.pkl")

    model_alk  = load_model("models/alkalinity_model.keras")
    model_con  = load_model("models/conductance_model.keras")
    model_phos = load_model("models/phosphorus_model.keras")

    submission = pd.read_csv(template_path)
    landsat    = pd.read_csv(landsat_path)
    climate    = pd.read_csv(climate_path)


    join_cols = ["Latitude","Longitude","Sample Date"]

    submission = submission.merge(landsat, on=join_cols, how="left")
    submission = submission.merge(climate, on=join_cols, how="left")

    submission = submission.drop_duplicates(subset=join_cols)


    for c in X_columns:
        if c not in submission.columns:
            submission[c] = np.nan

    X_submit = submission[list(X_columns)].copy()
    X_submit = X_submit.fillna(medians)


    if X_submit.isna().any().any():
        raise ValueError("NaNs remain after median fill")

    X_scaled = scaler_X.transform(X_submit)


    p_alk_scaled  = model_alk.predict(X_scaled)
    p_con_scaled  = model_con.predict(X_scaled)
    p_phos_scaled = model_phos.predict(X_scaled)


    p_alk = scaler_y_alk.inverse_transform(p_alk_scaled).flatten()
    p_con = scaler_y_con.inverse_transform(p_con_scaled).flatten()

    phos_log = scaler_y_phos.inverse_transform(p_phos_scaled)
    p_phos = np.exp(phos_log) - 1
    p_phos = p_phos.flatten()


    out = pd.DataFrame({
        "Latitude": submission["Latitude"],
        "Longitude": submission["Longitude"],
        "Sample Date": submission["Sample Date"],
        "Total Alkalinity": p_alk,
        "Electrical Conductance": p_con,
        "Dissolved Reactive Phosphorus": p_phos
    })

    out.to_csv(output_path,index=False)

    print("Submission saved:", output_path)
    print("Rows:", len(out))
