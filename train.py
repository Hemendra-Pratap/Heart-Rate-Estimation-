# train.py

import os

print("\n====================")
print("STEP 1: Building Dataset (X_data.npy, y_data.npy)")
print("====================")
os.system("python generate_dataset_optimized.py")

print("\n====================")
print("STEP 2: Train/Test Split (X_train/X_test)")
print("====================")
os.system("python train_test_split.py")

print("\n====================")
print("STEP 3: Train & Compare Models (hr_model.pkl)")
print("====================")
os.system("python train_model.py")

print("\nAll steps finished.")
