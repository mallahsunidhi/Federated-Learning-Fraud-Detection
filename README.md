# 🚀 Federated Learning for Credit Card Fraud Detection

This project implements a **Federated Learning-based fraud detection system** using distributed clients and a central aggregation server.

The system is designed to address **data privacy challenges** by ensuring that raw transaction data never leaves local nodes. Instead, only model updates are shared and aggregated using the **Federated Averaging (FedAvg)** algorithm.

In addition, a **centralized model** is trained and evaluated using a test dataset to provide a **baseline comparison** against the federated approach.

---

## 🎯 Objective

* Build a privacy-preserving fraud detection system
* Compare **Federated Learning vs Centralized Learning**
* Evaluate performance using realistic imbalanced data
* Analyze the impact of **threshold tuning** on model performance

---

## 🧠 Key Results

| Metric         | Value  |
| -------------- | ------ |
| Best Model     | FedAvg |
| Best Threshold | 0.9    |
| Accuracy       | 0.997  |
| Precision      | 0.415  |
| Recall         | 0.878  |
| F1 Score       | 0.564  |

---

## 📊 Model Performance

![Metrics Summary](images/metrics_summary.png)

---

## 📈 Metric Breakdown

![Metric Breakdown](images/metric_breakdown.png)

---

## 📉 Threshold Analysis

Performance variation with threshold tuning:

![Threshold Analysis](images/threshold_analysis.png)

---

## 🔍 Real-Time Prediction

Simulation of live transaction classification:

![Live Prediction](images/live_prediction.png)

---

## ⚙️ System Architecture

### 🔹 Federated Learning Workflow

1. Each client trains a local neural network on its private dataset
2. Model weights are sent to the central server
3. Server aggregates updates using **FedAvg**
4. Global model is redistributed to clients
5. Final model performs fraud classification

---

### 🔹 Centralized Model (Baseline)

* Trained using combined dataset
* Evaluated using **test_data.csv**
* Used to benchmark federated performance

---

## 🛠 Tech Stack

* **Python**
* **PyTorch**
* **Flower (FL Framework)**
* **Pandas, NumPy**
* **Scikit-learn**

---

## 📂 Project Structure

```
FEDERATED-FRAUD-SYSTEM/
│── client/                # Local training (FL clients)
│── server/                # Aggregation server
│── model/                 # Neural network architecture
│── utils/                 # Metrics & helper functions
│── images/                # Visual outputs
│── data/                  # Dataset (excluded from repo)
│── requirements.txt
│── README.md
```

---

## ⚙️ Execution Guide

### Install Dependencies

```
pip install -r requirements.txt
```

### Start Federated Server

```
python server/server.py
```

### Run Clients

```
python client/client_1.py
python client/client_2.py
```

---

## 📁 Dataset

Due to GitHub file size constraints, datasets are not included.

Required files:

* `creditcard.csv`
* `train_data.csv`
* `test_data.csv`

Place them inside the `data/` directory.

---

## 📊 Evaluation Strategy

The dataset is **highly imbalanced**, making accuracy an unreliable metric.

Key evaluation focus:

* **Precision** → correctness of fraud predictions
* **Recall** → ability to detect fraud cases
* **F1 Score** → balance between precision and recall

---

## 🎯 Key Features

* Federated Learning with Flower
* Privacy-preserving distributed training
* Centralized vs Federated performance comparison
* Threshold-based optimization
* Real-time prediction simulation

---

## 🔮 Future Enhancements

* Differential Privacy integration
* Secure Aggregation techniques
* Real-time monitoring dashboard
* Model checkpointing & experiment tracking

---

## ⚠️ Critical Insight

Although the model achieves **~99% accuracy**, this is influenced by class imbalance.

A more reliable interpretation:

* High **Recall (0.878)** → strong fraud detection capability
* Moderate **Precision (0.415)** → presence of false positives
* Balanced **F1 Score (0.564)** → realistic performance indicator

---

## 👩‍💻 Author

**Sunidhi Mallah**
