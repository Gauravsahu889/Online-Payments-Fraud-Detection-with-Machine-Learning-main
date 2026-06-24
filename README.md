# Online Payment Fraud Detection

A machine learning classifier that flags potentially fraudulent online transactions based on transaction type, amount, and account balance behavior — built and deployed as an interactive web app.

## Problem

Online payment platforms process millions of transactions daily, and even a small fraud rate translates into significant financial loss at scale. Manually reviewing every transaction isn't feasible, so the goal here is to learn patterns from historical transaction data that distinguish fraudulent transfers from legitimate ones, and use that to flag risky transactions automatically.

## Dataset

This project uses the **PaySim** synthetic dataset (sourced from Kaggle), which simulates mobile money transactions based on real transaction logs from an African mobile money provider. It contains **6.3M+ transaction records** across 11 fields, including:

- `step` – time unit (1 step = 1 hour)
- `type` – transaction type (CASH_OUT, PAYMENT, CASH_IN, TRANSFER, DEBIT)
- `amount` – transaction amount
- `oldbalanceOrg` / `newbalanceOrig` – sender's balance before/after the transaction
- `oldbalanceDest` / `newbalanceDest` – recipient's balance before/after the transaction
- `isFraud` – ground-truth fraud label

The dataset is heavily imbalanced — fraudulent transactions make up a very small fraction of total volume, which is typical of real-world fraud detection problems and shapes several of the modeling decisions below.

## Approach

1. **Exploratory analysis** – examined the distribution of transaction types, checked for missing values, and used correlation analysis to understand which features relate most strongly to fraud.
2. **Feature selection** – used transaction type, amount, and sender balance fields (`oldbalanceOrg`, `newbalanceOrig`) as model inputs, encoding transaction type numerically.
3. **Model training** – trained a Decision Tree classifier on an 90/10 train/test split to classify transactions as fraudulent or legitimate.
4. **Deployment** – serialized the trained model with Pickle and wrapped it in a Flask web app, where a user can input transaction details through a form and get a live fraud prediction.

## Tech Stack

`Python` · `Pandas` · `NumPy` · `Scikit-learn` · `Seaborn` / `Matplotlib` · `Plotly` · `Flask` · `Pickle`

## Running Locally

```bash
git clone <this-repo>
cd online-payments-fraud-detection
pip install -r requirements.txt
python app.py
```
Then open `http://localhost:5000` in your browser to use the prediction form.

## Limitations & Next Steps

Being transparent about where this stands:

- **Class imbalance isn't yet addressed.** Accuracy alone is a misleading metric on a dataset this imbalanced — a model that never predicts fraud could still score deceptively high. Precision, recall, F1-score, and a confusion matrix are more honest measures here and are planned next.
- **Only one model has been tried.** A Random Forest or XGBoost classifier, with hyperparameter tuning, would likely outperform a single untuned Decision Tree and is the next experiment.
- **Feature set is minimal.** Engineered features (e.g., whether a sender's balance drops to exactly zero, or whether the transaction amount exactly matches the old balance — both common fraud signals in this dataset) aren't yet included.

## Acknowledgments

Dataset: [PaySim — Synthetic Financial Dataset For Fraud Detection](https://www.kaggle.com/ealaxi/paysim1) (Kaggle).