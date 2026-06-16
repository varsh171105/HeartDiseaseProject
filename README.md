# Heart Disease Risk Prediction (Physics-Informed Neural Network)

An end-to-end Machine Learning project that predicts heart disease risk using PyTorch and Keras models, integrated with physics-informed physiological features. The repository includes training scripts, dataset, pre-trained models, and an interactive Streamlit dashboard.

## Features

- **Physics-Informed Features**: Implements custom engineered physiological indices:
  - **Flow Resistance**: Approximates cardiovascular flow resistance based on high blood pressure, high cholesterol, smoking status, and obesity.
  - **Cardiac Workload**: Estimates workload based on age, blood pressure, and palpitations.
  - **MAP (Mean Arterial Pressure) Proxy**: A proxy calculation using blood pressure, obesity, and sedentary levels.
  - **Atherosclerosis Index**: Relates age and high cholesterol levels.
  - **Risk Load**: Accumulated risk metric using age, diabetes, blood pressure, and smoking.
- **Dual Model Implementation**:
  - **PyTorch neural network** for structured patient risk prediction.
  - **Keras model** alternative training implementation.
- **Streamlit Interface**: Interactive web dashboard for making real-time predictions and displaying physics-informed feature stats.

## Project Structure

```
├── heart_disease_risk_dataset_earlymed.csv  # Patient dataset
├── train_pytorch.py                         # PyTorch training script
├── train.py                                 # Keras training script
├── heart_model.pth                          # Trained PyTorch weights
├── heart_model.keras                        # Trained Keras model
├── streamlit_app.py                         # Interactive Streamlit dashboard
├── app.py                                   # Alternative dashboard interface
├── .gitignore                               # Git ignore rules
└── README.md                                # Project documentation
```

## Setup Instructions

### 1. Prerequisites
Ensure you have Python 3.8+ installed.

### 2. Create a Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
Install the required packages (PyTorch, Streamlit, Numpy, Pandas, Scikit-learn, etc.):
```bash
pip install torch streamlit numpy pandas scikit-learn
# If using Keras/TensorFlow for train.py
pip install tensorflow keras
```

### 4. Running the Dashboard
Launch the Streamlit app to interact with the predictions:
```bash
streamlit run streamlit_app.py
```

## Training the Models

If you wish to re-train the models using the provided dataset:

- For PyTorch:
  ```bash
  python train_pytorch.py
  ```
- For Keras:
  ```bash
  python train.py
  ```

## License

This project is open-source and available under the MIT License.
