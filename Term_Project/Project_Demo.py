"""
====================================================================
CS 495 Deep Learning Project — LIVE DEMO
Bank Deposit Prediction
Team: Will Morrissey & Rosendo Balmaseda
====================================================================

This script is designed for the live project demo (04/29).
It trains the best model from our experiments and runs predictions
on prepared test cases to demonstrate the full ML pipeline.

How to run:
    python demo.py

Requirements:
    - bank.csv in the same directory
    - scikit-learn, pandas, numpy, matplotlib
====================================================================
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
import warnings
warnings.filterwarnings('ignore')
import time
import sys


# ===========================================================
# COLORS FOR TERMINAL OUTPUT
# ===========================================================
class C:
    GREEN = '\033[92m'
    RED = '\033[91m'
    BLUE = '\033[94m'
    YELLOW = '\033[93m'
    BOLD = '\033[1m'
    END = '\033[0m'


def header(text):
    print(f"\n{C.BOLD}{'=' * 64}{C.END}")
    print(f"{C.BOLD}{C.BLUE}  {text}{C.END}")
    print(f"{C.BOLD}{'=' * 64}{C.END}")


def subheader(text):
    print(f"\n{C.BOLD}--- {text} ---{C.END}")


def success(text):
    print(f"  {C.GREEN}✓{C.END} {text}")


def info(text):
    print(f"  {text}")


def prediction_display(label, confidence):
    if label == "YES":
        print(f"  {C.BOLD}{C.GREEN}>>> PREDICTION: YES — Customer likely to subscribe{C.END}")
        print(f"  {C.GREEN}    Confidence: {confidence:.1%}{C.END}")
    else:
        print(f"  {C.BOLD}{C.RED}>>> PREDICTION: NO — Customer unlikely to subscribe{C.END}")
        print(f"  {C.RED}    Confidence: {confidence:.1%}{C.END}")


# ===========================================================
# STEP 1: LOAD AND PREPARE DATA
# ===========================================================
header("CS 495 DEEP LEARNING — BANK DEPOSIT PREDICTION DEMO")
print(f"  Team: Will Morrissey & Rosendo Balmaseda")
print(f"  Model: Deep MLP with Feature Engineering + Tuning")
input(f"\n  {C.YELLOW}Press Enter to begin the demo...{C.END}")

header("STEP 1: Loading and Preparing Data")
t0 = time.time()

df = pd.read_csv('bank.csv')
success(f"Dataset loaded: {df.shape[0]:,} customers, {df.shape[1]} features")
success(f"Target: 'deposit' — {df['deposit'].value_counts()['yes']:,} yes / {df['deposit'].value_counts()['no']:,} no")

# Encode target
y = df['deposit'].map({'yes': 1, 'no': 0})

# Drop duration (data leakage — explained in presentation)
df_features = df.drop('duration', axis=1).copy()
success("Dropped 'duration' feature (data leakage)")

# Feature engineering
df_features['balance_per_age'] = df_features['balance'] / (df_features['age'] + 1)
df_features['age_group'] = pd.cut(df_features['age'], bins=[0, 25, 35, 50, 65, 100],
                                   labels=['young', 'early_career', 'mid_career', 'pre_retirement', 'retired'])
df_features['previously_contacted'] = (df_features['pdays'] != -1).astype(int)
df_features['contact_intensity'] = df_features['campaign'] / (df_features['previous'] + 1)
df_features['balance_negative'] = (df_features['balance'] < 0).astype(int)
df_features['balance_high'] = (df_features['balance'] > 5000).astype(int)
df_features['has_any_loan'] = ((df_features['housing'] == 'yes') | (df_features['loan'] == 'yes')).astype(int)
success("Created 7 engineered features")

# Preprocess
X = df_features.drop('deposit', axis=1)
numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_features = X.select_dtypes(include=['object', 'str', 'category']).columns.tolist()
X_encoded = pd.get_dummies(X, columns=categorical_features, drop_first=False)

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train[numeric_features] = scaler.fit_transform(X_train[numeric_features])
X_test[numeric_features] = scaler.transform(X_test[numeric_features])

feature_columns = X_encoded.columns.tolist()
success(f"Preprocessed: {X_encoded.shape[1]} features after one-hot encoding")
success(f"Train/test split: {X_train.shape[0]:,} train / {X_test.shape[0]:,} test")
success(f"Data preparation completed in {time.time()-t0:.1f}s")


# ===========================================================
# STEP 2: TRAIN THE MODEL
# ===========================================================
input(f"\n  {C.YELLOW}Press Enter to train the model...{C.END}")
header("STEP 2: Training the Tuned Deep MLP")

# Best hyperparameters from Phase 3 tuning
best_config = {
    'hidden_layer_sizes': (128, 64, 32),
    'alpha': 0.001,
    'learning_rate_init': 0.001,
    'activation': 'relu',
    'max_iter': 500,
    'random_state': 42,
    'early_stopping': True,
    'validation_fraction': 0.1
}

info(f"Architecture: Input({X_train.shape[1]}) → 128 → 64 → 32 → Output(1)")
info(f"Activation: ReLU | Optimizer: Adam | Alpha: {best_config['alpha']}")
info(f"Early stopping enabled | Validation fraction: 10%")
print()

t0 = time.time()
model = MLPClassifier(**best_config)
model.fit(X_train.values.astype(float), y_train.values)
train_time = time.time() - t0

success(f"Model trained in {train_time:.1f}s ({model.n_iter_} epochs)")
success(f"Final training loss: {model.loss_curve_[-1]:.4f}")


# ===========================================================
# STEP 3: EVALUATE ON TEST SET
# ===========================================================
input(f"\n  {C.YELLOW}Press Enter to evaluate on test set...{C.END}")
header("STEP 3: Test Set Evaluation")

test_preds = model.predict(X_test.values.astype(float))
test_proba = model.predict_proba(X_test.values.astype(float))

acc = accuracy_score(y_test, test_preds)
prec = precision_score(y_test, test_preds)
rec = recall_score(y_test, test_preds)
f1 = f1_score(y_test, test_preds)
cm = confusion_matrix(y_test, test_preds)

info(f"{C.BOLD}Accuracy:  {acc:.1%}{C.END}")
info(f"{C.BOLD}Precision: {prec:.1%}{C.END}")
info(f"{C.BOLD}Recall:    {rec:.1%}{C.END}")
info(f"{C.BOLD}F1-Score:  {f1:.1%}{C.END}")

print(f"\n  Confusion Matrix:")
print(f"                    Predicted No   Predicted Yes")
print(f"    Actually No:       {cm[0][0]:>5}          {cm[0][1]:>5}")
print(f"    Actually Yes:      {cm[1][0]:>5}          {cm[1][1]:>5}")


# ===========================================================
# STEP 4: LIVE TEST CASES
# ===========================================================
input(f"\n  {C.YELLOW}Press Enter to run test cases...{C.END}")
header("STEP 4: Live Predictions on Test Cases")

# Prepare test cases — realistic customer profiles
test_cases = [
    {
        'name': 'Retired Professional, Previous Success',
        'description': 'Age 65, retired, tertiary education, high balance, '
                       'no loans, previously contacted with successful outcome',
        'data': {
            'age': 65, 'job': 'retired', 'marital': 'married', 'education': 'tertiary',
            'default': 'no', 'balance': 15000, 'housing': 'no', 'loan': 'no',
            'contact': 'cellular', 'day': 15, 'month': 'mar', 'campaign': 1,
            'pdays': 30, 'previous': 1, 'poutcome': 'success'
        },
        'expected': 'YES (high balance, retired, previous success)'
    },
    {
        'name': 'Young Student, First Contact',
        'description': 'Age 22, student, single, moderate balance, no loans, '
                       'never contacted before',
        'data': {
            'age': 22, 'job': 'student', 'marital': 'single', 'education': 'tertiary',
            'default': 'no', 'balance': 2500, 'housing': 'no', 'loan': 'no',
            'contact': 'cellular', 'day': 10, 'month': 'apr', 'campaign': 1,
            'pdays': -1, 'previous': 0, 'poutcome': 'unknown'
        },
        'expected': 'YES (student, no debt, available funds)'
    },
    {
        'name': 'Blue-Collar Worker, Heavy Debt',
        'description': 'Age 38, blue-collar, married, secondary education, '
                       'low balance, housing + personal loans, multiple contacts',
        'data': {
            'age': 38, 'job': 'blue-collar', 'marital': 'married', 'education': 'secondary',
            'default': 'no', 'balance': 150, 'housing': 'yes', 'loan': 'yes',
            'contact': 'telephone', 'day': 20, 'month': 'may', 'campaign': 5,
            'pdays': -1, 'previous': 0, 'poutcome': 'unknown'
        },
        'expected': 'NO (low balance, heavy debt, many call attempts)'
    },
    {
        'name': 'Manager, Overdrawn Account',
        'description': 'Age 45, management, divorced, tertiary education, '
                       'negative balance, housing loan, previous campaign failure',
        'data': {
            'age': 45, 'job': 'management', 'marital': 'divorced', 'education': 'tertiary',
            'default': 'no', 'balance': -500, 'housing': 'yes', 'loan': 'no',
            'contact': 'unknown', 'day': 8, 'month': 'jun', 'campaign': 3,
            'pdays': 120, 'previous': 2, 'poutcome': 'failure'
        },
        'expected': 'NO (negative balance, previous failure)'
    },
    {
        'name': 'Wealthy Entrepreneur, No Prior Contact',
        'description': 'Age 50, entrepreneur, married, tertiary education, '
                       'very high balance, no loans, first contact',
        'data': {
            'age': 50, 'job': 'entrepreneur', 'marital': 'married', 'education': 'tertiary',
            'default': 'no', 'balance': 45000, 'housing': 'no', 'loan': 'no',
            'contact': 'cellular', 'day': 12, 'month': 'oct', 'campaign': 1,
            'pdays': -1, 'previous': 0, 'poutcome': 'unknown'
        },
        'expected': 'LIKELY YES (very high balance, no debt)'
    },
]



def predict_customer(case_data):
    """
    Takes a dictionary of raw customer features, applies the same
    preprocessing pipeline, and returns the model's prediction.
    """
    # Create a single-row DataFrame
    row = pd.DataFrame([case_data])

    # Apply feature engineering (same as training)
    row['balance_per_age'] = row['balance'] / (row['age'] + 1)
    row['age_group'] = pd.cut(row['age'], bins=[0, 25, 35, 50, 65, 100],
                               labels=['young', 'early_career', 'mid_career', 'pre_retirement', 'retired'])
    row['previously_contacted'] = (row['pdays'] != -1).astype(int)
    row['contact_intensity'] = row['campaign'] / (row['previous'] + 1)
    row['balance_negative'] = (row['balance'] < 0).astype(int)
    row['balance_high'] = (row['balance'] > 5000).astype(int)
    row['has_any_loan'] = ((row['housing'] == 'yes') | (row['loan'] == 'yes')).astype(int)

    # One-hot encode
    cat_cols = row.select_dtypes(include=['object', 'str', 'category']).columns.tolist()
    row_encoded = pd.get_dummies(row, columns=cat_cols, drop_first=False)

    # Align columns with training data (add missing columns as 0)
    for col in feature_columns:
        if col not in row_encoded.columns:
            row_encoded[col] = 0
    row_encoded = row_encoded[feature_columns]

    # Scale numeric features using the SAME scaler from training
    row_encoded[numeric_features] = scaler.transform(row_encoded[numeric_features])

    # Predict
    pred = model.predict(row_encoded.values.astype(float))[0]
    proba = model.predict_proba(row_encoded.values.astype(float))[0]

    return pred, proba


# Run each test case
for i, case in enumerate(test_cases, 1):
    subheader(f"Test Case {i}: {case['name']}")
    info(case['description'])
    print()

    # Show key features
    d = case['data']
    info(f"Age: {d['age']}  |  Job: {d['job']}  |  Balance: ${d['balance']:,}")
    info(f"Housing loan: {d['housing']}  |  Personal loan: {d['loan']}")
    info(f"Previous outcome: {d['poutcome']}  |  Campaign contacts: {d['campaign']}")
    print()

    pred, proba = predict_customer(case['data'])
    label = "YES" if pred == 1 else "NO"
    confidence = proba[1] if pred == 1 else proba[0]

    prediction_display(label, confidence)
    info(f"  Expected: {case['expected']}")
    print()

    if i < len(test_cases):
        input(f"  {C.YELLOW}Press Enter for next test case...{C.END}")


# ===========================================================
# STEP 5: INTERACTIVE MODE (optional)
# ===========================================================
header("STEP 5: Interactive Mode")
print(f"  You can now enter custom customer data to get predictions.")
print(f"  Type 'quit' to exit.\n")

while True:
    user_input = input(f"  {C.YELLOW}Enter a row number from the dataset (0-{len(df)-1}) or 'quit': {C.END}")

    if user_input.lower() in ['quit', 'q', 'exit']:
        break

    try:
        idx = int(user_input)
        if idx < 0 or idx >= len(df):
            print(f"  {C.RED}Invalid index. Choose 0 to {len(df)-1}.{C.END}")
            continue

        # Get the actual row from the dataset
        actual_row = df.iloc[idx]
        actual_deposit = actual_row['deposit']

        # Prepare input (exclude deposit and duration)
        case_data = actual_row.drop(['deposit', 'duration']).to_dict()

        print(f"\n  Customer #{idx}:")
        info(f"Age: {case_data['age']}  |  Job: {case_data['job']}  |  "
             f"Balance: ${case_data['balance']:,}")
        info(f"Housing: {case_data['housing']}  |  Loan: {case_data['loan']}  |  "
             f"Previous: {case_data.get('poutcome', 'unknown')}")
        print()

        pred, proba = predict_customer(case_data)
        label = "YES" if pred == 1 else "NO"
        confidence = proba[1] if pred == 1 else proba[0]

        prediction_display(label, confidence)
        info(f"  Actual answer: {C.BOLD}{actual_deposit.upper()}{C.END}")

        if (pred == 1 and actual_deposit == 'yes') or (pred == 0 and actual_deposit == 'no'):
            print(f"  {C.GREEN}✓ Correct prediction!{C.END}")
        else:
            print(f"  {C.RED}✗ Incorrect prediction{C.END}")
        print()

    except ValueError:
        print(f"  {C.RED}Please enter a valid number or 'quit'.{C.END}")


# ===========================================================
# END
# ===========================================================
header("DEMO COMPLETE")
print(f"  Thank you for watching!")
print(f"  Project: Bank Deposit Prediction")
print(f"  Team: Will Morrissey & Rosendo Balmaseda")
print(f"  Course: CS 495 Deep Learning\n")