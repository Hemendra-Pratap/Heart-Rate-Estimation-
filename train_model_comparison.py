import numpy as np
import pickle
import matplotlib.pyplot as plt
import pandas as pd

# 1. Import Algorithms
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor

# 2. Import Utilities
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score

def train_and_compare():
    print("="*60)
    print("🏆 MODEL COMPARISON & TRAINING")
    print("="*60)

    # --- 1. Load Data ---
    try:
        # Load raw split files (created by train_test_split.py)
        X_train = np.load('X_train.npy')
        y_train = np.load('y_train.npy')
        X_test  = np.load('X_test.npy')
        y_test  = np.load('y_test.npy')
        feature_names = np.load('feature_names.npy', allow_pickle=True)
        print(f"✓ Data Loaded: {X_train.shape[0]} training samples.")
    except FileNotFoundError:
        print("❌ Error: Split files not found. Run train_test_split.py first!")
        return

    # --- 2. Data Scaling (CRITICAL for SVR) ---
    # SVR fails if data isn't scaled. Trees (RF/XGB) don't care, but it helps.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # --- 3. Define the Models ---
    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=100, max_depth=15, random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBRegressor(
            n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42
        ),
        "SVR (Support Vector)": SVR(kernel='rbf', C=10, epsilon=0.1)
    }

    # --- 4. Training Loop ---
    results = []
    best_model_name = ""
    best_mae = float("inf")
    best_model_object = None

    print("\nStarting Training Loop...")
    print(f"{'Model Name':<25} | {'MAE (BPM)':<10} | {'Accuracy (R²)':<10}")
    print("-" * 55)

    for name, model in models.items():
        # Train
        model.fit(X_train_scaled, y_train)
        
        # Predict
        y_pred = model.predict(X_test_scaled)
        
        # Evaluate
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"{name:<25} | {mae:<10.2f} | {r2:<10.4f}")
        
        # Check if this is the best model so far
        if mae < best_mae:
            best_mae = mae
            best_model_name = name
            best_model_object = model
            
        results.append({'Model': name, 'MAE': mae, 'R2': r2})

    # --- 5. Save the Winner ---
    print("\n" + "="*60)
    print(f"🥇 WINNER: {best_model_name} (MAE: {best_mae:.2f} BPM)")
    print("="*60)

    save_package = {
        'model': best_model_object,
        'scaler': scaler,  # Must save scaler to use it in real-time!
        'feature_names': feature_names
    }
    
    with open('hr_model.pkl', 'wb') as f:
        pickle.dump(save_package, f)
    print("💾 Best model saved to 'hr_model.pkl'")

    # --- 6. Visualization of the Winner ---
    y_pred_best = best_model_object.predict(X_test_scaled)
    
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, y_pred_best, alpha=0.5, color='green', label=f'{best_model_name} Predictions')
    plt.plot([40, 180], [40, 180], 'r--', linewidth=2, label='Perfect Line')
    plt.xlabel("Actual Heart Rate")
    plt.ylabel("Predicted Heart Rate")
    plt.title(f"Best Model Performance: {best_model_name}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

if __name__ == "__main__":
    train_and_compare()