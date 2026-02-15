#Libary and Function Handler
#Suppress warnings
import warnings
warnings.filterwarnings('ignore')
#Libaries
import matplotlib.pyplot as plt
import seaborn as sns

# Data manipulation and analysis
import numpy as np
import pandas as pd

# Multi-dimensional arrays and datasets (e.g., NetCDF, Zarr)
import xarray as xr

# Geospatial raster data handling with CRS support
import rioxarray as rxr

# Raster operations and spatial windowing
import rasterio
from rasterio.windows import Window

# Feature preprocessing and data splitting
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from scipy.spatial import cKDTree

# Machine Learning
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import RandomizedSearchCV

# Planetary Computer tools for STAC API access and authentication
import pystac_client
import planetary_computer as pc
from odc.stac import stac_load
from pystac.extensions.eo import EOExtension as eo

from datetime import date
from tqdm import tqdm
import os 

#Combining Dataset Function
def combine_two_datasets(d1, d2, d3):

    join_cols = ["Latitude", "Longitude", "Sample Date"]

    data = d1.merge(d2, on=join_cols, how="inner")
    data = data.merge(d3, on=join_cols, how="inner")

    print("Merged dataset shape:", data.shape)

    return data

#Split data into response and predictive variables (X and Y)
def split_xy(data, target_cols):
    # 1. Isolate the target variables (the 3 water quality metrics)
    y = data[target_cols]
    
    # 2. Define exactly what we want to get rid of
    # We drop the targets AND the spatial coordinates
    to_drop = list(target_cols) + ['Latitude', 'Longitude']
    
    # 3. Drop them (errors='ignore' prevents a crash if they were already removed)
    X = data.drop(columns=to_drop, errors='ignore')
    
    # 4. Filter for only numeric features (Raster values, etc.)
    X = X.select_dtypes(include=[np.number])
    
    print(f"Features remaining: {list(X.columns)}")
    return X, y


#Split Data for Training Function
def split_data_train(X, y, test_size=0.3, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    return X_train, X_test, y_train, y_test

#Scale Data Function
def scale_data(X_train, X_test):
    scaler = StandardScaler()
    
    # 1. Store the names before they are erased
    feature_names = X_train.columns 
    
    # 2. Scale (This is where they turn into 1, 2, 3...)
    X_train_scaled_values = scaler.fit_transform(X_train)
    X_test_scaled_values = scaler.transform(X_test)
    
    # 3. Force the names back on!
    X_train_scaled = pd.DataFrame(X_train_scaled_values, columns=feature_names)
    X_test_scaled = pd.DataFrame(X_test_scaled_values, columns=feature_names)
    
    return X_train_scaled, X_test_scaled, scaler