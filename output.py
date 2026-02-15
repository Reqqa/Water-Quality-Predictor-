
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import os

def evaluate_model(model, X_test, y_test, output_names=['Alkalinity', 'Conductance', 'Phosphorus']):
    #Make predictions using model from input.py
    predictions = model.predict(X_test)
    
    #Convert y_test to numpy array if it's a DataFrame (Fault Tolerance Addon )
    if isinstance(y_test, pd.DataFrame):
        y_test_array = y_test.values
    else:
        y_test_array = y_test
    
    #Calculate metrics for each output
    metrics = []
    
    for i, name in enumerate(output_names):
        y_true = y_test_array[:, i]
        y_pred = predictions[:, i]
        
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        # Mean Absolute Percentage Error
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10))) * 100
        
        metrics.append({
            'Output': name,
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'R²': r2,
            'MAPE (%)': mape
        })
    
    metrics_df = pd.DataFrame(metrics)

    print(metrics_df.to_string(index=False))
    return metrics_df, predictions


def plot_predictions(y_test, predictions, output_names=['Alkalinity', 'Conductance', 'Phosphorus'], 
                     save_path='results'):
    #Convert y_test to numpy array if it's a DataFrame (Utility Function)
    if isinstance(y_test, pd.DataFrame):
        y_test_array = y_test.values
    else:
        y_test_array = y_test
    
    #Create results directory if it doesn't exist
    os.makedirs(save_path, exist_ok=True)
    
    # Set style
    sns.set_style("whitegrid")
    
    #Scatter plot, predicted vs actual
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for i, (ax, name) in enumerate(zip(axes, output_names)):
        y_true = y_test_array[:, i]
        y_pred = predictions[:, i]
        
        # Scatter plot
        ax.scatter(y_true, y_pred, alpha=0.5, s=20)
        
        # Perfect prediction line
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
        
        # R² score
        r2 = r2_score(y_true, y_pred)
        ax.text(0.05, 0.95, f'R² = {r2:.4f}', transform=ax.transAxes, 
                fontsize=12, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        ax.set_xlabel(f'Actual {name}', fontsize=12)
        ax.set_ylabel(f'Predicted {name}', fontsize=12)
        ax.set_title(f'{name}: Predicted vs Actual', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{save_path}/predicted_vs_actual.png', dpi=300, bbox_inches='tight')
    print(f"Saved Plot in: {save_path}/predicted_vs_actual.png")
    plt.close()
    
    
    #residual plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for i, (ax, name) in enumerate(zip(axes, output_names)):
        y_true = y_test_array[:, i]
        y_pred = predictions[:, i]
        residuals = y_true - y_pred
        
        ax.scatter(y_pred, residuals, alpha=0.5, s=20)
        ax.axhline(y=0, color='r', linestyle='--', lw=2)
        
        ax.set_xlabel(f'Predicted {name}', fontsize=12)
        ax.set_ylabel('Residuals', fontsize=12)
        ax.set_title(f'{name}: Residual Plot', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{save_path}/residual_plots.png', dpi=300, bbox_inches='tight')
    print(f"Saved Plot in: {save_path}/residual_plots.png")
    plt.close()
    
    
    #error distribution histogram
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for i, (ax, name) in enumerate(zip(axes, output_names)):
        y_true = y_test_array[:, i]
        y_pred = predictions[:, i]
        errors = y_true - y_pred
        
        ax.hist(errors, bins=50, edgecolor='black', alpha=0.7)
        ax.axvline(x=0, color='r', linestyle='--', lw=2, label='Zero Error')
        ax.axvline(x=errors.mean(), color='g', linestyle='--', lw=2, label=f'Mean: {errors.mean():.3f}')
        
        ax.set_xlabel('Prediction Error', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title(f'{name}: Error Distribution', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{save_path}/error_distributions.png', dpi=300, bbox_inches='tight')
    print(f"Saved plot in: {save_path}/error_distributions.png")
    plt.close()


def plot_training_history(history, save_path='results'):
    os.makedirs(save_path, exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss plot
    axes[0].plot(history.history['loss'], label='Training Loss', linewidth=2)
    if 'val_loss' in history.history:
        axes[0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss (MSE)', fontsize=12)
    axes[0].set_title('Model Loss Over Epochs', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # MAE plot
    axes[1].plot(history.history['mae'], label='Training MAE', linewidth=2)
    if 'val_mae' in history.history:
        axes[1].plot(history.history['val_mae'], label='Validation MAE', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('MAE', fontsize=12)
    axes[1].set_title('Mean Absolute Error Over Epochs', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{save_path}/training_history.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}/training_history.png")
    plt.close()


def save_predictions_to_csv(y_test, predictions, output_names=['Alkalinity', 'Conductance', 'Phosphorus'], 
                            save_path='results/predictions.csv'):

    #Convert y_test to numpy array if it's a DataFrame
    if isinstance(y_test, pd.DataFrame):
        y_test_array = y_test.values
    else:
        y_test_array = y_test
    
    #Create directory if needed
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    #Create DataFrame
    data = {}
    for i, name in enumerate(output_names):
        data[f'{name}_Actual'] = y_test_array[:, i]
        data[f'{name}_Predicted'] = predictions[:, i]
        data[f'{name}_Error'] = y_test_array[:, i] - predictions[:, i]
    
    df = pd.DataFrame(data)
    df.to_csv(save_path, index=False)
    print(f"Saved predictions to: {save_path}")
    
    return df


def generate_full_report(model, X_test, y_test, history=None, 
                        output_names=['Alkalinity', 'Conductance', 'Phosphorus'],
                        save_path='results'):
    os.makedirs(save_path, exist_ok=True)
    
    # Evaluate model
    metrics_df, predictions = evaluate_model(model, X_test, y_test, output_names)
    
    # Save metrics to CSV
    metrics_df.to_csv(f'{save_path}/metrics.csv', index=False)
    print(f"Saved metrics to: {save_path}/metrics.csv")
    
    # Generate visualizations
    plot_predictions(y_test, predictions, output_names, save_path)
    
    # Plot training history if available
    if history is not None:
        plot_training_history(history, save_path)
    
    # Save predictions
    save_predictions_to_csv(y_test, predictions, output_names, f'{save_path}/predictions.csv')
    
    
    return metrics_df, predictions


#Run the neural network on (submission template.csv) (may be in the different file )