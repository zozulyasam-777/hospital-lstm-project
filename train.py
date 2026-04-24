import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt

# stand only error messages
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# setting
WINDOW_SIZE = 12          # depth of forecast
NUM_SERIES = 767           # num of time series
EPOCHS = 30               
BATCH_SIZE = 32           
MODEL_SAVE_PATH = "hospital_lstm_model.keras"
DATA_FILE = "hospital_dataset.ts"  # filename in same dir

def parse_tsf(file_path):
    """Parse .ts/.tsf file in Monash format"""
    series_list = []
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        in_data = False
        for line in f:
            line = line.strip()
            if line == "@data":
                in_data = True
                continue
            if not in_data or not line or line.startswith('#'):
                continue
            parts = [p.strip() for p in line.split(':') if p.strip()]
            if len(parts) < 1:
                continue
            try:
                values_str = parts[-1]
                clean_vals = []
                for p in values_str.split(','):
                    p = p.strip().strip("'\"")
                    if p and p.lower() not in ['?', 'na', 'nan', '']:
                        clean_vals.append(float(p))
                if clean_vals:
                    series_list.append(clean_vals)
            except ValueError:
                continue
    return series_list

def main():
    print("="*30)
    print("Hospital LSTM Forecasting | Train the model!")
    print("="*30)

    # 1. Data load
    print(f"\nLoading data from '{DATA_FILE}'...")
    if not os.path.exists(DATA_FILE):
        print(f" File '{DATA_FILE}' not found!")
        return
    
    try:
        print("Parsing time series data...")
        all_series = parse_tsf(DATA_FILE)
        print(f"Loaded: {len(all_series)} time series")
    except Exception as e:
        print(f"! Parsing error: {e}")
        return

    # 🔢 Global normalization setup
    print("\nCalculating global min/max for normalization...")
    all_values = np.concatenate(all_series)
    global_min, global_max = all_values.min(), all_values.max()
    print(f"Global range: {global_min:.2f} → {global_max:.2f}")

    def normalize(series):
        return (series - global_min) / (global_max - global_min + 1e-8)

    def denormalize(value):
        return value * (global_max - global_min) + global_min

    # 2. Data preparation (sliding windows + normalization)
    print("Sequence preparation...")
    X_list, y_list = [], []

    for i in range(min(NUM_SERIES, len(all_series))):
        # Normalize BEFORE creating windows
        series = normalize(np.array(all_series[i], dtype=np.float32))
        if len(series) < WINDOW_SIZE + 1:
            continue
            
        for j in range(len(series) - WINDOW_SIZE):
            X_list.append(series[j : j + WINDOW_SIZE])
            y_list.append(series[j + WINDOW_SIZE])

    if not X_list:
        print(" No training examples created.")
        return

    X = np.array(X_list, dtype=np.float32).reshape(-1, WINDOW_SIZE, 1)
    y = np.array(y_list, dtype=np.float32)
    print(f"Ready: {X.shape[0]} examples | Input shape: {X.shape[1:]}")

    # 3. building model
    print("\nBuilding LSTM-arch...")
    model = Sequential([
        LSTM(64, activation="relu", input_shape=(WINDOW_SIZE, 1), return_sequences=True),
        Dropout(0.2),
        LSTM(32, activation="relu"),
        Dropout(0.2),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    model.summary()

    # 4. training
    print("\nStarting training...")
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1)
    ]
    history = model.fit(
        X, y,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.2,
        callbacks=callbacks,
        verbose=1
    )

    # 5. Saving model
    print(f"\nSaving model in '{MODEL_SAVE_PATH}'...")
    model.save(MODEL_SAVE_PATH)
    print("Model saved successfully!")

    # 6. Fast test (with denormalization)
    print("\nFast forecast on first data:")
    test_X = X[:1]
    pred_norm = model.predict(test_X, verbose=0)[0, 0]
    
    # Convert back to original scale
    pred_real = denormalize(pred_norm)
    real_real = denormalize(y[0])
    
    print(f"   Input (last 5 values, normalized): {test_X[0, -5:, 0].round(2)}")
    print(f"   Real value (denormalized): {real_real:.1f}")
    print(f"   Model forecast (denormalized): {pred_real:.1f}")
    print(f"   Validation MAE (normalized): {min(history.history['val_mae']):.4f}")

    print("\nTraining finished!")

    # Visual evaluation on multiple examples
    print("\n Generating forecast visualization...")
    try:
        # Choose a time series to visualize
        original_series = all_series[0]  # Raw, not normalized
        series_normalized = normalize(np.array(original_series, dtype=np.float32))
        # Take last 30 points as history, forecast next 12
        history_len = 30
        forecast_steps = 12
        # Prepare input: last WINDOW_SIZE points
        input_seq = series_normalized[-WINDOW_SIZE:].reshape(1, WINDOW_SIZE, 1)
        # Generate forecasts step by step
        forecasts_norm = []
        current_seq = input_seq.copy()
        for _ in range(forecast_steps):
            pred = model.predict(current_seq, verbose=0)[0, 0]
            forecasts_norm.append(pred)
            # Shift window: remove first, add prediction
            current_seq = np.roll(current_seq, -1, axis=1)
            current_seq[0, -1, 0] = pred
        # Denormalize everything
        history_raw = original_series[-history_len:]
        forecasts_raw = [denormalize(f) for f in forecasts_norm]
        # Create plot
        plt.figure(figsize=(12, 5))
        plt.plot(range(len(history_raw)), history_raw, 'b-', linewidth=2, label='History (actual)')
        plt.plot(range(len(history_raw), len(history_raw) + len(forecasts_raw)), 
                 forecasts_raw, 'r--', linewidth=2, marker='o', label='Forecast')
        # Add actual next values if available (for comparison)
        if len(original_series) > len(history_raw) + len(forecasts_raw):
            actual_future = original_series[len(history_raw):len(history_raw)+len(forecasts_raw)]
            plt.plot(range(len(history_raw), len(history_raw) + len(actual_future)), 
                     actual_future, 'g-.', linewidth=2, marker='x', label='Actual future')
        plt.title('Hospital Demand Forecast - LSTM Model', fontsize=14, fontweight='bold')
        plt.xlabel('Time steps (months)', fontsize=12)
        plt.ylabel('Demand (patients/items)', fontsize=12)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Save plot
        plt.savefig('forecast_visualization.png', dpi=150, bbox_inches='tight')
        print("✓ Plot saved as 'forecast_visualization.png'")
        print("  (Open it to see how well the model forecasts)")
        
    except ImportError:
        print(" matplotlib not installed. Install with: pip install matplotlib")
    except Exception as e:
        print(f" Could not generate plot: {e}")

    print("Next step: upload model to Hugging Face Hub")

if __name__ == "__main__":
    main()