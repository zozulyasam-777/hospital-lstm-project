import os
from huggingface_hub import HfApi, create_repo, upload_file
from huggingface_hub.utils import HfHubHTTPError

REPO_ID = "SamProkop777/hospital-lstm-forecast"

# Files for download
MODEL_FILE = "hospital_lstm_model.keras"
IMAGE_FILE = "forecast_visualization.png"

# Text for Model Card (README)
README_CONTENT = """---
license: mit
tags:
  - time-series-forecasting
  - lstm
  - keras
  - tensorflow
  - healthcare
datasets:
  - monash/hospital
metrics:
  - mae
---

# Hospital Demand Forecasting (LSTM Baseline)

A model for predicting demand for medical services/products based on historical data.

## Description
That LSTM-model (Long Short-Term Memory), trained on a dataset **Monash Time Series (Hospital)**.
The dataset contains 767 monthly time series for the period 2000-2006yy.

**Task:** Predict the value of the next Установка зависимостейmonth based on the previous 12 months.

## Architecture
- **Type:** Deep Learning (LSTM)
- **Framework:** TensorFlow / Keras 3
- **Layers:**
  - LSTM (64 units, return_sequences=True)
  - Dropout (0.2)
  - LSTM (32 units)Установка зависимостей
  - Dropout (0.2)
  - Dense (1 unit)
- **Training:** Adam optimizer, MSE loss.

## Limits (Baseline)
This version usr a Global Normalization.
- The means that the model works best on averaged data.
- For series with low amplitude or outliers, the model may produce a forecast close to the average value across the entire dataset ("straight line").
- For production, it is recommended to implement order normalization (Per-series normalization).

## How to use

### 1. Installing dependencies
```bash
pip install tensorflow keras huggingface_hub

### 2. Download and forecast
from tensorflow.keras.models import load_model
import numpy as np

# to load model
model = load_model("hospital_lstm_model.keras")

# Example of input data (12 normalized values [0..1])
# IMPORTANT: To get the result, you need to apply the same normalization as during training
input_data = np.random.rand(1, 12, 1).astype(np.float32)

prediction = model.predict(input_data)
print(f"Forecast (normalized): {prediction[0][0]:.4f}")

The forecast_visualization.png file shows an example of the model's operation
(Red line is the forecast, Green line is the reality)


### Author
Created for educational purposes.

"""
def main():
    print("="*30)
    print("Upload to Hugging Face Hub")
    print("="*50)

    # 1. Checking the model file
    if not os.path.exists(MODEL_FILE):
        print(f" model file'{MODEL_FILE}' no file!")
        print(" begining first train.py")
        return

    # 2. Authorization
    print("\n🔐 Checking Hugging Face login...")
    api = HfApi()
    try:
        user = api.whoami()
        print(f"Successfully: {user['name']}")
    except Exception as e:
        print("Authorization error.")
        print("Run in the console: huggingface-cli login")
        return

    # 3. Создание репозитория
    print(f"\n Creating a repository: {REPO_ID}")
    try:
        create_repo(repo_id=REPO_ID, repo_type="model", exist_ok=True)
        print("The repository is ready (or already exists)")
    except Exception as e:
        print(f"Creation error:{e}")
        return

    # 4. Generation README.md
    print("Generation README.md...")
    with open("README.md", "w", encoding="utf-8") as f:
        f.write(README_CONTENT)

    # 5. Uploading files
    files_to_upload = [
        (MODEL_FILE, "Model weights"),
        ("README.md", "Model Card"),
    ]

    # add chart
    if os.path.exists(IMAGE_FILE):
        files_to_upload.append((IMAGE_FILE, "Forecast Plot"))

    for file_path, desc in files_to_upload:
        if os.path.exists(file_path):
            print(f"⬆️ Loading {desc} ({file_path})...")
            try:
                upload_file(
                    path_or_fileobj=file_path,
                    path_in_repo=file_path,
                    repo_id=REPO_ID,
                    repo_type="model",
                )
                print(f" {desc} loaded")
            except Exception as e:
                print(f" Download error {file_path}: {e}")
        else:
            print(f"⏭️ {file_path} not found, skip it")

    # Финал
    print("\n" + "="*50)
    print("Successfully!")
    print(f" This model is available at:")
    print(f"https://huggingface.co/{REPO_ID}")
    
if __name__ == "__main__":
    main()