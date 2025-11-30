import numpy as np
from sklearn.model_selection import train_test_split
import os

def perform_split():
    print("="*40)
    print("✂️  DATA SPLITTING (TRAIN/TEST)")
    print("="*40)

    # 1. Load the Full Dataset
    if not os.path.exists('X_data.npy') or not os.path.exists('y_data.npy'):
        print("❌ Error: X_data.npy or y_data.npy not found.")
        print("   Run feature_extraction.py first!")
        return

    print("Loading dataset...", end=" ")
    X = np.load('X_data.npy')
    y = np.load('y_data.npy')
    print("Done.")

    # 2. Data Cleaning (Crucial Step)
    # Sometimes FFT produces NaNs or Infinity. We must replace them with 0.
    if np.isnan(X).any() or np.isinf(X).any():
        print("⚠️  Warning: Data contains NaNs or Infinity. Cleaning now...")
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    else:
        print("✓ Data is clean (No NaNs found).")

    # 3. Perform the Split (80% Train, 20% Test)
    # random_state=42 ensures the split is the same every time you run it
    print("Splitting data (80% Train, 20% Test)...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 4. Save the Split Files
    np.save('X_train.npy', X_train)
    np.save('X_test.npy', X_test)
    np.save('y_train.npy', y_train)
    np.save('y_test.npy', y_test)

    # 5. Summary
    print("\n" + "-"*40)
    print("✅ SPLIT COMPLETE & SAVED")
    print("-" * 40)
    print(f"Training Samples: {X_train.shape[0]}")
    print(f"Testing Samples:  {X_test.shape[0]}")
    print(f"Total Features:   {X_train.shape[1]}")
    print("\nFiles created:")
    print(" - X_train.npy, y_train.npy")
    print(" - X_test.npy,  y_test.npy")

if __name__ == "__main__":
    perform_split()