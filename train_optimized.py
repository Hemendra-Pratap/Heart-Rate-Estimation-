import numpy as np
import pickle
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_absolute_error, r2_score

def train_optimized():
    print("="*50)
    print("🚀 HYPERPARAMETER TUNING (GRID SEARCH)")
    print("="*50)

    # 1. Load Data
    X_train = np.load('X_train.npy')
    y_train = np.load('y_train.npy')
    X_test = np.load('X_test.npy')
    y_test = np.load('y_test.npy')
    feature_names = np.load('feature_names.npy', allow_pickle=True)

    print(f"Training on {X_train.shape[0]} samples with {X_train.shape[1]} features (POS + CHROM).")

    # 2. Define the Search Space
    # We will try all combinations of these parameters
    param_grid = {
        'n_estimators': [100, 300, 500],       # More trees = better accuracy
        'max_depth': [10, 20, 30, None],       # Deeper trees = more complex patterns
        'min_samples_split': [2, 5],           # Regularization
        'min_samples_leaf': [1, 2]             # Regularization
    }

    # 3. Initialize Grid Search
    rf = RandomForestRegressor(random_state=42, n_jobs=-1)
    
    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=3,                   # 3-Fold Cross Validation
        n_jobs=-1,              # Use all CPU cores
        verbose=2,
        scoring='neg_mean_absolute_error'
    )

    print("\n⏳ Starting Grid Search (This takes time)...")
    grid_search.fit(X_train, y_train)

    # 4. Get Best Model
    best_model = grid_search.best_estimator_
    print("\n" + "="*50)
    print(f"✅ BEST PARAMS FOUND: {grid_search.best_params_}")
    print("="*50)

    # 5. Evaluate
    y_pred = best_model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"\n📊 FINAL ACCURACY:")
    print(f"MAE: {mae:.2f} BPM")
    print(f"R²:  {r2:.4f}")

    # 6. Save
    save_package = {'model': best_model, 'feature_names': feature_names}
    with open('hr_model.pkl', 'wb') as f:
        pickle.dump(save_package, f)
    print("💾 Optimized model saved as 'hr_model.pkl'")

    # 7. Plot
    plt.figure(figsize=(10,6))
    plt.scatter(y_test, y_pred, alpha=0.5, color='green')
    plt.plot([40, 180], [40, 180], 'r--')
    plt.title(f"Optimized Model (R²: {r2:.3f})")
    plt.xlabel("Actual HR"); plt.ylabel("Predicted HR")
    plt.show()

if __name__ == "__main__":
    train_optimized()