# 🚨 Credit Card Fraud Detection

> **A machine learning pipeline to flag fraudulent transactions in real time — built with Logistic Regression, Decision Tree, and Random Forest, complete with class‑imbalance fixes and a simple Tkinter GUI for interactive testing.**

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Jupyter](https://img.shields.io/badge/Notebook-Jupyter-orange)
![GUI](https://img.shields.io/badge/GUI-Tkinter-lightgrey)

---

## 🎯 Why This Project?

Credit‑card fraud costs the global economy **billions every year**.
The challenge? **Fraudulent transactions are extremely rare** — fewer than 0.2 % of all transactions in the public dataset are fraud.
This project shows how to build a detector that can find those needles in a haystack **without being fooled by the imbalance**.

---

## 📊 Dataset

- **Source:** [Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Transactions:** 284,807 (31 features)
- **Fraud cases:** 492 (0.172 %)
- **Features:** `Time`, `V1`–`V28` (PCA‑transformed), `Amount`, `Class`

> The data is **highly imbalanced**, making accuracy alone a misleading metric — we focus on **recall, precision, and F1‑score** for the fraud class.

---

## ⚙️ What’s Inside

| Step | Description |
|------|-------------|
| **1. EDA** | Visualise distributions, check for nulls, understand the imbalance. |
| **2. Preprocessing** | Scale `Amount` and `Time`; handle missing values. |
| **3. Handling Imbalance** | **Undersampling** of the majority class & **Oversampling (SMOTE)**. |
| **4. Modelling** | Train **Logistic Regression**, **Decision Tree**, and **Random Forest** on each balanced set. |
| **5. Evaluation** | Confusion matrix, precision, recall, F1‑score, ROC‑AUC. |
| **6. GUI** | A simple **Tkinter** app that lets users input a transaction and get a **fraud / not‑fraud** prediction with probability. |

---

## 🚀 Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/Sachin-Kumar30/credit-card-fraud-detection.git
cd credit-card-fraud-detection

2. Install dependencies

pip install -r requirements.txt

3. Download the dataset
Go to Kaggle Credit Card Fraud Detection

Place creditcard.csv in the project root.

4. Run the notebook
bash
jupyter notebook "Credit Card Fraud Detection Using Machine Learning.ipynb"
5. Launch the GUI
python
python gui.py
📈 Model Performance (example)
Model	Precision (Fraud)	Recall (Fraud)	F1‑Score (Fraud)	ROC‑AUC
Logistic Regression	0.85	0.80	0.82	0.94
Decision Tree	0.78	0.82	0.80	0.91
Random Forest	0.88	0.86	0.87	0.96
Values are illustrative — actual results may vary.

🖥️ GUI Preview
https://via.placeholder.com/600x400?text=Credit+Card+Fraud+Detection+GUI

🔧 Tech Stack
https://img.shields.io/badge/Python-3.8+-blue
https://img.shields.io/badge/Scikit--learn-1.0+-orange
https://img.shields.io/badge/Pandas-1.0+-lightgrey
https://img.shields.io/badge/NumPy-1.20+-blue
https://img.shields.io/badge/Matplotlib-3.0+-green
https://img.shields.io/badge/Seaborn-0.11+-red
https://img.shields.io/badge/Imbalanced--learn-0.8+-purple
https://img.shields.io/badge/Tkinter-built--in-success

📂 Project Structure
text
credit-card-fraud-detection/
├── Credit Card Fraud Detection Using Machine Learning.ipynb  # main notebook
├── README.md
├── requirements.txt
└── gui.py
💡 Key Takeaways
Accuracy is dangerous on imbalanced data — a model that always predicts “not fraud” achieves >99% accuracy but catches zero fraud.

SMOTE creates synthetic fraud examples and often improves recall.

Random Forest consistently outperformed the single‑tree and linear models on this dataset.

🤝 Contributing
Found a bug? Have an idea? Open an issue or submit a PR.

## 📜 License

MIT © [SACHIN KUMAR](https://github.com/Sachin-Kumar30)