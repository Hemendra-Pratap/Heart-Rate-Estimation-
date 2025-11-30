import numpy as np
from scipy.fft import fft, fftfreq
from scipy.stats import skew, kurtosis

class FeatureExtractor:
    def __init__(self, fps=30):
        self.fps = fps

    def _calculate_POS(self, rgb_window):
        # Normalize
        means = np.mean(rgb_window, axis=0) + 1e-6
        norm_rgb = rgb_window / means
        r, g, b = norm_rgb[:, 0], norm_rgb[:, 1], norm_rgb[:, 2]
        
        # POS Projections
        S1 = g - b
        S2 = g + b - (2 * r)
        alpha = np.std(S1) / (np.std(S2) + 1e-6)
        return S1 + (alpha * S2)

    def _calculate_CHROM(self, rgb_window):
        """
        Chrominance-Based Method (Robust to motion/specular reflection)
        """
        # Normalize
        means = np.mean(rgb_window, axis=0) + 1e-6
        norm_rgb = rgb_window / means
        r, g, b = norm_rgb[:, 0], norm_rgb[:, 1], norm_rgb[:, 2]

        # CHROM Projections
        X = 3 * r - 2 * g
        Y = 1.5 * r + g - 1.5 * b
        
        # Alpha Tuning
        alpha = np.std(X) / (np.std(Y) + 1e-6)
        return X - (alpha * Y)

    def _get_spectral_features(self, signal_1d):
        n = len(signal_1d)
        if n == 0: return 0, 0, 0
        
        # Detrending
        signal_1d = signal_1d - np.mean(signal_1d)
        
        # FFT
        fft_val = np.abs(fft(signal_1d))
        freqs = fftfreq(n, 1/self.fps)
        
        mask = (freqs >= 0.7) & (freqs <= 4.0)
        valid_freqs = freqs[mask]
        valid_fft = fft_val[mask]
        
        if len(valid_fft) == 0: return 0, 0, 0
        
        idx = np.argmax(valid_fft)
        dom_freq = valid_freqs[idx]
        power = valid_fft[idx]
        snr = power / (np.mean(valid_fft) + 1e-6)
        
        return dom_freq, snr, power

    def extract_features(self, clean_rgb_signal):
        features = {}
        
        # 1. Green Channel (Basic)
        features.update(self._process_channel(clean_rgb_signal[:, 1], 'g'))
        
        # 2. POS Algorithm (Advanced)
        pos_sig = self._calculate_POS(clean_rgb_signal)
        features.update(self._process_channel(pos_sig, 'pos'))

        # 3. CHROM Algorithm (New & Advanced)
        chrom_sig = self._calculate_CHROM(clean_rgb_signal)
        features.update(self._process_channel(chrom_sig, 'chrom'))
            
        return features

    def _process_channel(self, signal, name):
        f = {}
        freq, snr, power = self._get_spectral_features(signal)
        f[f'{name}_freq'] = freq
        f[f'{name}_bpm'] = freq * 60
        f[f'{name}_snr'] = snr
        f[f'{name}_std'] = np.std(signal)
        f[f'{name}_skew'] = skew(signal)
        f[f'{name}_kurt'] = kurtosis(signal)
        return f