# 🏥 Hospital Demand Forecasting with LSTM

[![Hugging Face](https://img.shields.io/badge/🤗_Model-HuggingFace-yellow)](https://huggingface.co/SamProkop777/hospital-lstm-forecast)
[![Python](https://img.shields.io/badge/Python-3.8+-blue)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/Framework-TensorFlow-orange)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

## 📖 About the Project

This project demonstrates how to use **Long Short-Term Memory (LSTM)** networks for time series forecasting. 
I used the **Monash Time Series Repository (Hospital Dataset)**, which contains 767 monthly records from 2000 to 2006.

**Goal:** Train a neural network to predict next month's demand based on the previous 12 months of historical data.

## 🛠 Tech Stack

- **Python 3.12**
- **TensorFlow 2.x / Keras** – model building and training
- **NumPy** – data manipulation and preprocessing
- **Matplotlib** – visualization of forecasts
- **Hugging Face Hub** – model hosting and sharing

## 📊 Results & Visualization

The model follows this architecture:  
`LSTM(64) → Dropout(0.2) → LSTM(32) → Dense(1)`

It was trained for 30 epochs with **Early Stopping** to prevent overfitting.

### 📈 Forecast Example
The image below shows how the model performs on a test series:
- 🔵 **Blue line**: Historical data (last 30 months)
- 🔴 **Red line**: Model forecast (next 12 months)
- 🟢 **Green line**: Actual values (for comparison)

![Forecast Visualization](forecast_visualization.png)

> 💡 **Note:** This version uses global normalization and serves as a **baseline model**. It captures general trends well, but may smooth out sharp peaks in highly volatile series. Per-series normalization is recommended for production use.

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt

### 2. Prepare the Data
Download the dataset from Zenodo or the Hugging Face dataset hub.
Extract the .ts or .tsf file and place it in the project root directory.

### 3. Train the Model
python train.py

The script will automatically parse the data, train the LSTM, and save the weights to hospital_lstm_model.keras.

###  4. Check the Results
After training, the script will print the validation metrics and save a forecast chart as forecast_visualization.png.

🤗 Model on Hugging Face
You can download the trained weights, view the Model Card, and test the implementation here:
👉 Hugging Face Repository

📂 Project Structure

hospital-lstm-forecast/
├── train.py                  # Main training script
├── upload_to_hf.py           # Script to publish the model
├── forecast_visualization.png# Generated forecast chart
├── requirements.txt          # Python dependencies
├── README.md                 # Project documentation
└── .gitignore                # Git ignore rules

👤 Author
Built for educational purposes to practice RNN/LSTM workflows and MLOps basics.
Feel free to fork, experiment, or suggest improvements!
© 2026 zozulyasam-777. Distributed under the MIT License.




