import os
import cv2
import numpy as np

# Load Haar Cascade once
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def get_face_box(frame):
    """
    Optimization 1: Downscale image before detection.
    This makes detection ~4x faster without losing accuracy.
    """
    scale_factor = 0.5 # Resize to 50%
    
    # Resize
    small_frame = cv2.resize(frame, None, fx=scale_factor, fy=scale_factor)
    gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
    
    # Detect
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    if len(faces) > 0:
        (x, y, w, h) = faces[0]
        # Scale coordinates back up to original size
        return int(x / scale_factor), int(y / scale_factor), int(w / scale_factor), int(h / scale_factor)
    
    return None

def extract_skin_mean(frame, box):
    """
    Applies Skin Masking to the detected face box.
    """
    x, y, w, h = box
    
    # Extract ROI (slightly smaller to avoid edges)
    roi_x = x + int(w * 0.15)
    roi_y = y + int(h * 0.1)
    roi_w = int(w * 0.7)
    roi_h = int(h * 0.7)
    
    # Clamp to frame boundaries
    max_h, max_w = frame.shape[:2]
    roi_x = max(0, roi_x)
    roi_y = max(0, roi_y)
    roi_w = min(roi_w, max_w - roi_x)
    roi_h = min(roi_h, max_h - roi_y)
    
    face_roi = frame[roi_y:roi_y+roi_h, roi_x:roi_x+roi_w]
    
    if face_roi.size == 0: return None

    # Skin Segmentation (YCrCb method)
    ycrcb = cv2.cvtColor(face_roi, cv2.COLOR_BGR2YCrCb)
    lower_skin = np.array([0, 133, 77], dtype=np.uint8)
    upper_skin = np.array([255, 173, 127], dtype=np.uint8)
    
    mask = cv2.inRange(ycrcb, lower_skin, upper_skin)
    
    # Check if we detected enough skin
    non_zero_count = cv2.countNonZero(mask)
    
    if non_zero_count > 50:
        mean_color = cv2.mean(face_roi, mask=mask)[:3] # (B, G, R)
        return (mean_color[2], mean_color[1], mean_color[0]) # Return RGB
    
    # Fallback: Whole ROI mean
    return face_roi.reshape(-1, 3).mean(axis=0)[::-1]

def load_single_subject(subject_dir):
    video_path = os.path.join(subject_dir, "vid.avi")
    gt_path = os.path.join(subject_dir, "ground_truth.txt")

    if not os.path.exists(video_path) or not os.path.exists(gt_path):
        return None

    # 1. Load Ground Truth
    try:
        gt_data = np.loadtxt(gt_path)
    except: return None

    gt_bpm = None
    if gt_data.ndim == 2:
        if gt_data.shape[0] < gt_data.shape[1]:
            for row in gt_data:
                if 40 < np.mean(row) < 180:
                    gt_bpm = row
                    break
        else:
            for col in range(gt_data.shape[1]):
                if 40 < np.mean(gt_data[:, col]) < 180:
                    gt_bpm = gt_data[:, col]
                    break
    elif gt_data.ndim == 1:
        gt_bpm = gt_data

    if gt_bpm is None: return None

    # 2. Load Video (With Optimization)
    cap = cv2.VideoCapture(video_path)
    rgb_means = []
    
    # Optimization 2: Track face across frames
    last_box = None
    frame_count = 0
    detect_interval = 3 # Detect only every 3rd frame
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        # Determine if we need to run heavy detection
        if frame_count % detect_interval == 0 or last_box is None:
            box = get_face_box(frame)
            if box is not None:
                last_box = box
        
        # Extract signal using current or last known box
        if last_box is not None:
            mean_val = extract_skin_mean(frame, last_box)
            if mean_val is not None:
                rgb_means.append(mean_val)
            else:
                rgb_means.append(rgb_means[-1] if rgb_means else [0,0,0])
        else:
            # No face found ever? Use center of image as fallback
            h, w = frame.shape[:2]
            center_crop = frame[h//4:3*h//4, w//4:3*w//4]
            rgb_means.append(center_crop.reshape(-1, 3).mean(axis=0)[::-1])
            
        frame_count += 1

    cap.release()
    rgb_means = np.array(rgb_means)

    # Sync
    min_len = min(len(gt_bpm), len(rgb_means))
    return {"rgb": rgb_means[:min_len], "gt": gt_bpm[:min_len], "subject": os.path.basename(subject_dir)}

# -------------------------------------------------------
# FIXED: THIS FUNCTION IS NOW RESTORED FOR EDA
# -------------------------------------------------------
def load_ubfc_dataset(root_dir):
    dataset = []
    if not os.path.exists(root_dir):
        print(f"Error: Path {root_dir} does not exist.")
        return []

    print("Scanning subjects...", flush=True)
    subjects = sorted(os.listdir(root_dir))
    
    for i, name in enumerate(subjects):
        subject_dir = os.path.join(root_dir, name)
        if os.path.isdir(subject_dir):
            # Print progress because loading is slow with face detection
            print(f"Loading {name}...", end="\r", flush=True) 
            result = load_single_subject(subject_dir)
            if result is not None:
                dataset.append(result)
                
    print(f"\nFinished loading {len(dataset)} subjects.")
    return dataset

if __name__ == "__main__":
    ROOT = r"C:\Users\hp\Desktop\Heart_Rate\Data"
    # Test speed on first subject
    subs = [x for x in os.listdir(ROOT) if os.path.isdir(os.path.join(ROOT, x))]
    if subs:
        print(f"Testing Speed on {subs[0]}...")
        import time
        start = time.time()
        data = load_single_subject(os.path.join(ROOT, subs[0]))
        end = time.time()
        print(f"✅ Processed {len(data['rgb'])} frames in {end-start:.2f} seconds")