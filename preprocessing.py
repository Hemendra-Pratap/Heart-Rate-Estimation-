import numpy as np
from scipy import signal

class SignalPreprocessor:
    """
    Handles cleaning of raw RGB signals for Heart Rate Estimation.
    Pipeline: Detrending -> Bandpass Filtering -> Normalization
    """
    
    def __init__(self, fps=30, low_freq=0.7, high_freq=4.0):
        """
        Args:
            fps (int): Frames per second (UBFC is usually 30).
            low_freq (float): Min HR frequency (0.7Hz = 42 BPM).
            high_freq (float): Max HR frequency (4.0Hz = 240 BPM).
        """
        self.fps = fps
        self.low_freq = low_freq
        self.high_freq = high_freq

    def apply_detrending(self, raw_signal):
        """
        Step 1: Detrending
        Removes 'slow' trends like lighting shifts or head movement.
        """
        # linear detrending removes the straight-line slope
        return signal.detrend(raw_signal, axis=0)

    def apply_bandpass_filter(self, data):
        """
        Step 2: Bandpass Filter
        Keeps only frequencies between 0.7Hz and 4.0Hz (Human HR range).
        Removes high-frequency camera noise and low-frequency artifacts.
        """
        nyquist_freq = 0.5 * self.fps
        low = self.low_freq / nyquist_freq
        high = self.high_freq / nyquist_freq
        
        # 4th order Butterworth filter
        b, a = signal.butter(4, [low, high], btype='band')
        
        # filtfilt applies filter forward & backward (zero phase distortion)
        filtered_data = signal.filtfilt(b, a, data, axis=0)
        return filtered_data

    def normalize_signal(self, data):
        """
        Step 3: Normalization (Z-Score)
        Scales signal to have Mean=0 and Std=1. 
        Crucial so the ML model looks at 'shape' not 'brightness'.
        """
        mean = np.mean(data, axis=0)
        std = np.std(data, axis=0)
        return (data - mean) / (std + 1e-6)

    def process_pipeline(self, raw_rgb):
        """
        Main function to run the full sequence.
        Input: Raw RGB array (Frames, 3)
        Output: Cleaned RGB array (Frames, 3)
        """
        # 1. Detrend
        detrended = self.apply_detrending(raw_rgb)
        
        # 2. Filter
        filtered = self.apply_bandpass_filter(detrended)
        
        # 3. Normalize
        normalized = self.normalize_signal(filtered)
        
        return normalized

# -------------------------------------------------------
# Unit Test (Runs only if you run this file directly)
# -------------------------------------------------------
if __name__ == "__main__":
    # Simulate a 10-second noisy signal to test the class
    t = np.linspace(0, 10, 300) 
    
    # Create artificial signal: Sine Wave (HR) + Trend (Light) + Noise
    clean_hr = np.sin(2 * np.pi * 1.2 * t) # 1.2 Hz = 72 BPM
    trend = 0.5 * t 
    noise = np.random.normal(0, 0.2, 300)
    
    raw = clean_hr + trend + noise
    raw_3d = np.column_stack([raw, raw, raw]) # Simulate 3 channels
    
    processor = SignalPreprocessor()
    clean = processor.process_pipeline(raw_3d)
    
    print(f"Test Successful!")
    print(f"Raw Mean: {np.mean(raw_3d):.2f} -> Clean Mean: {np.mean(clean):.2f} (Should be ~0)")