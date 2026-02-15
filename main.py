#Python Environment Used: C:\Users\User\AppData\Local\Programs\Python\Python313\python.exe

import sys
import os
import pandas as pd 
import numpy as np
import joblib

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from data_loader import fetch_data
from handler import scale_data, split_data_train, split_xy
from input import create_model
from output import generate_full_report

import tensorflow as tf
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.preprocessing import StandardScaler
from keras import optimizers

np.random.seed(67)
tf.random.set_seed(67)


df = fetch_data()

target = ['Total Alkalinity', 'Electrical Conductance', 'Dissolved Reactive Phosphorus']
X, y = split_xy(df, target)


os.makedirs("models", exist_ok=True)
joblib.dump(X.median(), "models/train_feature_medians.pkl")

y = y.values


X_train, X_test, y_train, y_test = split_data_train(X, y)

X_train_scaled, X_test_scaled, scaler_X = scale_data(X_train, X_test)


y_train_alk = y_train[:,0]
y_test_alk  = y_test[:,0]

y_train_con = y_train[:,1]
y_test_con  = y_test[:,1]

# log transform phosphorus
y_train_phos = np.log(y_train[:,2] + 1)
y_test_phos  = np.log(y_test[:,2] + 1)


scaler_y_alk  = StandardScaler()
scaler_y_con  = StandardScaler()
scaler_y_phos = StandardScaler()

y_train_alk  = scaler_y_alk.fit_transform(y_train_alk.reshape(-1,1))
y_test_alk   = scaler_y_alk.transform(y_test_alk.reshape(-1,1))

y_train_con  = scaler_y_con.fit_transform(y_train_con.reshape(-1,1))
y_test_con   = scaler_y_con.transform(y_test_con.reshape(-1,1))

y_train_phos = scaler_y_phos.fit_transform(y_train_phos.reshape(-1,1))
y_test_phos  = scaler_y_phos.transform(y_test_phos.reshape(-1,1))


joblib.dump(scaler_y_alk,  "models/scaler_y_alk.pkl")
joblib.dump(scaler_y_con,  "models/scaler_y_con.pkl")
joblib.dump(scaler_y_phos, "models/scaler_y_phos.pkl")

input_dim = X_train_scaled.shape[1]

model_alkalinity  = create_model(input_dim,1)
model_conductance = create_model(input_dim,1)
model_phosphorus  = create_model(input_dim,1)

model_phosphorus.compile(
    optimizer=optimizers.Adam(0.001),
    loss='huber',
    metrics=['mae','mse']
)

callbacks = [
    EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5)
]

histories = {}
models = {}

for name, model, yt in [
    ('Alk', model_alkalinity, y_train_alk),
    ('Con', model_conductance, y_train_con),
    ('Phos', model_phosphorus, y_train_phos)
]:
    h = model.fit(
        X_train_scaled, yt,
        validation_split=0.2,
        epochs=200,
        batch_size=64,
        callbacks=callbacks,
        verbose=1
    )
    histories[name] = h
    models[name] = model


pred_alk = scaler_y_alk.inverse_transform(
    model_alkalinity.predict(X_test_scaled)
).flatten()

pred_con = scaler_y_con.inverse_transform(
    model_conductance.predict(X_test_scaled)
).flatten()

pred_phos_log_scaled = model_phosphorus.predict(X_test_scaled)
pred_phos_log = scaler_y_phos.inverse_transform(pred_phos_log_scaled)
pred_phos = np.exp(pred_phos_log) - 1

predictions_combined = np.column_stack([pred_alk, pred_con, pred_phos])

y_test_combined = np.column_stack([
    scaler_y_alk.inverse_transform(y_test_alk).flatten(),
    scaler_y_con.inverse_transform(y_test_con).flatten(),
    np.exp(scaler_y_phos.inverse_transform(y_test_phos)) - 1
])

class DummyModel:
    def __init__(self,p): self.p=p
    def predict(self,X): return self.p

generate_full_report(
    DummyModel(predictions_combined),
    X_test_scaled,
    y_test_combined,
    history=list(histories.values())[0],
    output_names=['Alkalinity','Conductance','Phosphorus'],
    save_path='results'
)


model_alkalinity.save('models/alkalinity_model.keras')
model_conductance.save('models/conductance_model.keras')
model_phosphorus.save('models/phosphorus_model.keras')

joblib.dump(scaler_X,'models/scaler_X.pkl')


from submission_predictor import generate_submission_predictions

generate_submission_predictions(
    template_path="submission_template.csv",
    output_path="results/submission_result.csv",
    X_columns=X.columns
)
