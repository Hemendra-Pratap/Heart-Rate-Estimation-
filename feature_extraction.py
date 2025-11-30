import numpy as np
import os
import sys

# 1. IMPORT ONLY THE SINGLE LOADER
from load_data import load_single_subject

# 2. IMPORT HELPERS
from preprocessing import SignalPreprocessor
from feature_engineering import FeatureExtractor

def generate_dataset_optimized(root_dir, window_size=240, step_size=30):
    print(f"Checking data folder: {root_dir}", flush=True)
    
    if not os.path.exists(root_dir):
        print(f"❌ Error: Folder not found at {root_dir}")
        return

    # Get list of subject folders
    subject_folders = [f for f in sorted(os.listdir(root_dir)) if os.path.isdir(os.path.join(root_dir, f))]
    
    if len(subject_folders) == 0:
        print("❌ Error: No subject folders found inside Data directory.", flush=True)
        return

    print(f"✓ Found {len(subject_folders)} subject folders. Starting Iterative Extraction...", flush=True)

    # Initialize Classes
    preprocessor = SignalPreprocessor(fps=30)
    engineer = FeatureExtractor(fps=30)
    
    # Master lists to hold all features
    X_all = []
    y_all = []
    
    # ---------------------------------------------------------
    # ITERATIVE LOOP (Load -> Process -> Clear Memory)
    # ---------------------------------------------------------
    for i, folder_name in enumerate(subject_folders):
        full_folder_path = os.path.join(root_dir, folder_name)
        
        # A. LOAD ONE SUBJECT
        # print(f"Processing {folder_name}...", end=" ", flush=True)
        subject_data = load_single_subject(full_folder_path)
        
        if subject_data is None:
            print(f"⚠️ Skipped {folder_name} (Load Failed)")
            continue

        raw_rgb = subject_data['rgb']
        gt_bpm = subject_data['gt']
        
        # Check Length
        if len(raw_rgb) < window_size:
            print(f"⚠️ Skipped {folder_name} (Too short: {len(raw_rgb)} frames)")
            continue

        # B. PROCESS (SLIDING WINDOW)
        samples_count = 0
        for start_idx in range(0, len(raw_rgb) - window_size, step_size):
            # Slice
            rgb_window = raw_rgb[start_idx : start_idx + window_size]
            gt_window = gt_bpm[start_idx : start_idx + window_size]
            
            # Preprocess
            clean_window = preprocessor.process_pipeline(rgb_window)
            
            # Extract
            feats = engineer.extract_features(clean_window)
            avg_hr = np.mean(gt_window)
            
            # Store
            X_all.append(list(feats.values()))
            y_all.append(avg_hr)
            samples_count += 1
            
        print(f"[{i+1}/{len(subject_folders)}] {folder_name}: Extracted {samples_count} samples.", flush=True)
        
        # C. FREE MEMORY (Critical Step)
        del subject_data
        del raw_rgb
        del gt_bpm

    # ---------------------------------------------------------
    # SAVE RESULTS
    # ---------------------------------------------------------
    if len(X_all) > 0:
        print("\nSaving data to disk...", flush=True)
        X = np.array(X_all)
        y = np.array(y_all)
        
        np.save('X_data.npy', X)
        np.save('y_data.npy', y)
        
        # Save feature names
        dummy = engineer.extract_features(np.zeros((window_size, 3)))
        np.save('feature_names.npy', list(dummy.keys()))
        
        print("="*40)
        print("✅ SUCCESS!")
        print(f"Total Training Samples: {X.shape[0]}")
        print("Files saved: X_data.npy, y_data.npy")
    else:
        print("\n❌ Error: No samples were generated. Check your data files.")

if __name__ == "__main__":
    # ENSURE THIS PATH IS CORRECT
    ROOT_PATH = r"C:\Users\hp\Desktop\Heart_Rate\Data"
    
    generate_dataset_optimized(ROOT_PATH)