# WFC-Net: trained model and inference code

This folder provides the trained WFC-Net model and inference code referenced in the manuscript's
data availability statement.

## Contents

- `wfc_net_canonical.keras` — the trained Keras model.
- `wfc_net_scaler.pkl` — the `RobustScaler` fit on the training pool's WPD features. Required at
  inference time: raw WPD coefficients must be scaled with this exact scaler before being passed
  to the model.
- `inference.py` — loads the model + scaler, computes the WPD Haar Level-3 representation for one
  or more raw AE waveforms, and prints a Corrosion/Fatigue prediction for each.
- `requirements.txt` — Python package requirements.

## Usage

```bash
pip install -r requirements.txt
python inference.py --input your_signals.npy   # shape (n_signals, 7168)
```

## Data

Raw experimental data is not included in this repository. It is available from the corresponding
author upon reasonable request.
