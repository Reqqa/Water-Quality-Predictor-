#Data Management
from handler import combine_two_datasets
import pandas as pd
import numpy as np

def fetch_data():
    # Load Data
    wq_df = pd.read_csv('water_quality_training_dataset.csv')
    landsat_df = pd.read_csv('landsat_features_training.csv')
    terra_df = pd.read_csv('terraclimate_features_training.csv')
    
    print("All datasets loaded successfully.")
    print("WQ columns:", list(wq_df.columns))
    print("Landsat columns:", list(landsat_df.columns))
    print("Terra columns:", list(terra_df.columns))
    
    wq_data = combine_two_datasets(wq_df, landsat_df, terra_df)
    
    wq_data = wq_data.fillna(wq_data.median(numeric_only=True))
    print("Missing values filled with median.")
    
    numeric_cols = wq_data.select_dtypes(include=np.number).columns.tolist()
    
    #Latitude and Longitude check
    keep_cols = numeric_cols.copy()
    for col in ["Latitude", "Longitude"]:
        if col in wq_data.columns and col not in keep_cols:
            keep_cols.append(col)
    
    #Handle Duplicates
    keep_cols = list(dict.fromkeys(keep_cols))
    
    wq_data_opt = wq_data[keep_cols]
    
    print(f"Final dataset shape: {wq_data_opt.shape}")
    print(f"Number of unique columns: {len(wq_data_opt.columns)}")
    
    return wq_data_opt