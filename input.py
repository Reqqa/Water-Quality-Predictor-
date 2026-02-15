
import tensorflow as tf
from keras import layers, models, optimizers, regularizers

def create_model(input_dim, output_dim=1, learning_rate=0.001):
    
    model = models.Sequential([
        layers.Dense(256, activation='leaky_relu', input_shape=(input_dim,), 
                     kernel_regularizer=regularizers.l2(0.001)),
        layers.BatchNormalization(),  # Stabilize training
        layers.Dropout(0.3),   
        

        layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(0.001)),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        
        layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(0.001)),
        layers.BatchNormalization(),
        layers.Dropout(0.2),

        layers.Dense(32,activation='relu'),

        layers.Dense(output_dim, activation='linear')
    ])
    
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss='mse',
        metrics=['mae', 'mse']
    )
    
    return model