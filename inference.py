"""
WFC-Net inference script.

Loads a trained WFC-Net model + its RobustScaler, computes the WPD Haar
Level-3 approximation representation for one or more raw AE waveforms, and
outputs a Corrosion (0) / Fatigue (1) prediction for each.

Usage:
    python inference.py --input signals.npy
    python inference.py --input signals.csv

Input format: a 2D array of shape (n_signals, 7168), one raw AE waveform
per row, at the same sampling configuration used for this dataset.
"""
import argparse
import numpy as np
import pywt
import joblib
import tensorflow as tf

MODEL_PATH = "wfc_net_canonical.keras"
SCALER_PATH = "wfc_net_scaler.pkl"


def wpd_l3_approx(row, wavelet="haar"):
    return pywt.wavedec(row, wavelet=wavelet, level=3, mode="periodization")[0]


def wpd_approx_batch(X, wavelet="haar"):
    return np.array([wpd_l3_approx(row, wavelet) for row in X])


def load_signals(path):
    if path.endswith(".npy"):
        return np.load(path)
    return np.loadtxt(path, delimiter=",")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to .npy or .csv of raw AE waveforms (n_signals, 7168)")
    args = parser.parse_args()

    X_raw = load_signals(args.input)
    if X_raw.ndim == 1:
        X_raw = X_raw[None, :]

    X_wpd = wpd_approx_batch(X_raw)

    scaler = joblib.load(SCALER_PATH)
    X_s = scaler.transform(X_wpd).reshape(-1, X_wpd.shape[1], 1)

    model = tf.keras.models.load_model(MODEL_PATH)
    probs = model.predict(X_s, verbose=0).ravel()
    preds = (probs >= 0.5).astype(int)

    labels = {0: "Corrosion", 1: "Fatigue"}
    for i, (p, prob) in enumerate(zip(preds, probs)):
        print(f"Signal {i}: {labels[p]} (probability of Fatigue = {prob:.4f})")


if __name__ == "__main__":
    main()
