"""
CS 495 Deep Learning Project - Phase 1
Bank Deposit Prediction

This script covers the complete Phase 1 pipeline:
  Step 1: Load and explore the dataset
  Step 2: Exploratory Data Analysis (EDA) with visualizations
  Step 3: Preprocessing pipeline (encoding, splitting, scaling)
  Step 4: Baseline models (dummy + logistic regression)

Dataset: Bank Marketing Dataset for Deposit Prediction (Kaggle)
Target:  deposit (yes/no) — binary classification
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score,
                             confusion_matrix, classification_report)


# ===========================================================
# STEP 1: Load and Explore the Dataset
# ===========================================================
print("=" * 60)
print("STEP 1: LOAD AND EXPLORE THE DATASET")
print("=" * 60)

# Load the dataset (update this path to match your local file)
df = pd.read_csv('bank.csv')

print(f"\nRows: {df.shape[0]}")
print(f"Columns: {df.shape[1]}")
print(f"Column names: {df.columns.tolist()}")

# Separate numeric vs categorical columns
numeric_features = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_features = df.select_dtypes(include=['object', 'str']).columns.tolist()
# Remove target from categorical list for display purposes
cat_display = [c for c in categorical_features if c != 'deposit']

print(f"\nNumeric features ({len(numeric_features)}): {numeric_features}")
print(f"Categorical features ({len(cat_display)}): {cat_display}")

print(f"\nMissing values:\n{df.isnull().sum()}")

print(f"\nNumeric feature summary:")
print(df[numeric_features].describe().round(1))

print(f"\nCategorical feature unique values:")
for col in cat_display:
    print(f"  {col}: {df[col].nunique()} unique values")

print(f"\nTarget variable distribution:")
print(df['deposit'].value_counts())
print(df['deposit'].value_counts(normalize=True).round(3))

print(f"\nFirst 5 rows:")
print(df.head().to_string())


# ===========================================================
# STEP 2: Exploratory Data Analysis (EDA)
# ===========================================================
print(f"\n{'=' * 60}")
print("STEP 2: EXPLORATORY DATA ANALYSIS (EDA)")
print("=" * 60)

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('EDA: How Features Relate to Term Deposit Subscription',
             fontsize=16, y=1.02)

# --- Plot 1: Target variable distribution ---
ax = axes[0, 0]
colors = ['#E24B4A', '#1D9E75']
df['deposit'].value_counts().plot(kind='bar', ax=ax, color=colors)
ax.set_title('Target: Deposit (yes/no)')
ax.set_ylabel('Count')
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
for p in ax.patches:
    ax.annotate(f'{int(p.get_height())}',
                (p.get_x() + p.get_width() / 2., p.get_height()),
                ha='center', va='bottom', fontsize=11)

# --- Plot 2: Age distribution by deposit ---
ax = axes[0, 1]
df[df['deposit'] == 'yes']['age'].hist(
    ax=ax, bins=30, alpha=0.6, label='Yes', color='#1D9E75')
df[df['deposit'] == 'no']['age'].hist(
    ax=ax, bins=30, alpha=0.6, label='No', color='#E24B4A')
ax.set_title('Age Distribution by Deposit')
ax.set_xlabel('Age')
ax.legend()

# --- Plot 3: Balance distribution by deposit ---
ax = axes[0, 2]
df[df['deposit'] == 'yes']['balance'].hist(
    ax=ax, bins=50, alpha=0.6, label='Yes', color='#1D9E75',
    range=(-2000, 10000))
df[df['deposit'] == 'no']['balance'].hist(
    ax=ax, bins=50, alpha=0.6, label='No', color='#E24B4A',
    range=(-2000, 10000))
ax.set_title('Balance Distribution by Deposit')
ax.set_xlabel('Balance')
ax.legend()

# --- Plot 4: Deposit rate by job ---
ax = axes[1, 0]
job_deposit = df.groupby('job')['deposit'].apply(
    lambda x: (x == 'yes').mean()).sort_values(ascending=True)
job_deposit.plot(kind='barh', ax=ax, color='#534AB7')
ax.set_title('Deposit Rate by Job')
ax.set_xlabel('Proportion saying Yes')
ax.axvline(x=df['deposit'].eq('yes').mean(), color='red',
           linestyle='--', alpha=0.7, label='Overall avg')
ax.legend()

# --- Plot 5: Housing loan effect ---
ax = axes[1, 1]
housing_deposit = df.groupby('housing')['deposit'].value_counts(
    normalize=True).unstack()
housing_deposit.plot(kind='bar', ax=ax, color=colors)
ax.set_title('Deposit by Housing Loan Status')
ax.set_ylabel('Proportion')
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
ax.legend(title='Deposit')

# --- Plot 6: Previous outcome effect ---
ax = axes[1, 2]
pout_deposit = df.groupby('poutcome')['deposit'].apply(
    lambda x: (x == 'yes').mean()).sort_values(ascending=True)
pout_deposit.plot(kind='barh', ax=ax, color='#D85A30')
ax.set_title('Deposit Rate by Previous Outcome')
ax.set_xlabel('Proportion saying Yes')
ax.axvline(x=df['deposit'].eq('yes').mean(), color='red',
           linestyle='--', alpha=0.7, label='Overall avg')
ax.legend()

plt.tight_layout()
plt.savefig('eda_visualizations.png', dpi=150, bbox_inches='tight')
plt.show()

# Print key EDA insights
print(f"\nOverall deposit rate: {df['deposit'].eq('yes').mean():.1%}")

print(f"\nDeposit rate by job (top 3):")
for job, rate in job_deposit.tail(3).items():
    print(f"  {job}: {rate:.1%}")

print(f"\nDeposit rate by job (bottom 3):")
for job, rate in job_deposit.head(3).items():
    print(f"  {job}: {rate:.1%}")

print(f"\nDeposit rate by housing loan:")
for h in ['yes', 'no']:
    rate = df[df['housing'] == h]['deposit'].eq('yes').mean()
    print(f"  Housing={h}: {rate:.1%}")

print(f"\nDeposit rate by previous outcome:")
for p in df['poutcome'].unique():
    rate = df[df['poutcome'] == p]['deposit'].eq('yes').mean()
    print(f"  {p}: {rate:.1%}")


# ===========================================================
# STEP 3: Preprocessing Pipeline
# ===========================================================
print(f"\n{'=' * 60}")
print("STEP 3: PREPROCESSING PIPELINE")
print("=" * 60)

# --- 3a: Separate features (X) from target (y) ---
# IMPORTANT: We drop 'duration' because of data leakage.
# Call duration is only known AFTER a call happens, so it
# cannot be used to predict outcomes before making calls.
X = df.drop(['deposit', 'duration'], axis=1)
y = df['deposit']

print("\nSTEP 3a: Separate features from target")
print(f"  Features shape: {X.shape}")
print(f"  Target shape: {y.shape}")
print(f"  NOTE: 'duration' dropped due to data leakage")

# --- 3b: Encode the target variable ---
# Convert 'yes'/'no' to 1/0 for the model
y = y.map({'yes': 1, 'no': 0})
print(f"\nSTEP 3b: Encode target (yes=1, no=0)")
print(f"  Distribution:\n{y.value_counts()}")

# --- 3c: Identify column types ---
numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_features = X.select_dtypes(include=['object', 'str']).columns.tolist()

print(f"\nSTEP 3c: Identify column types")
print(f"  Numeric ({len(numeric_features)}): {numeric_features}")
print(f"  Categorical ({len(categorical_features)}): {categorical_features}")

# --- 3d: One-hot encode categorical features ---
# This converts text categories into binary (0/1) columns
# so the neural network can process them as numbers
# WITHOUT imposing false ordinal relationships.
print(f"\nSTEP 3d: One-hot encoding")
print(f"  Shape BEFORE encoding: {X.shape}")

X = pd.get_dummies(X, columns=categorical_features, drop_first=False)

print(f"  Shape AFTER encoding: {X.shape}")
print(f"  New columns from 'job': "
      f"{[c for c in X.columns if c.startswith('job_')]}")
print(f"  Dimensionality increase: "
      f"{X.shape[1] - len(numeric_features)} new columns from "
      f"{len(categorical_features)} categorical features")

# --- 3e: Train/Test Split (BEFORE scaling!) ---
# We split first so the scaler never sees test data.
# stratify=y ensures both sets have the same class ratio.
print(f"\nSTEP 3e: Train/Test Split")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"  X_train: {X_train.shape}")
print(f"  X_test:  {X_test.shape}")
print(f"  y_train distribution:\n"
      f"{y_train.value_counts(normalize=True).round(3)}")
print(f"  y_test distribution:\n"
      f"{y_test.value_counts(normalize=True).round(3)}")

# --- 3f: Feature Scaling ---
# StandardScaler transforms each numeric feature to have
# mean=0 and std=1, putting all features on a level playing field.
# CRITICAL: fit on training data ONLY, then transform both sets.
# Fitting on test data would be data leakage.
print(f"\nSTEP 3f: Feature Scaling (StandardScaler)")
scaler = StandardScaler()

print(f"  Scaling columns: {numeric_features}")
print(f"  BEFORE - age mean: {X_train['age'].mean():.1f}, "
      f"balance mean: {X_train['balance'].mean():.1f}")

X_train[numeric_features] = scaler.fit_transform(X_train[numeric_features])
X_test[numeric_features] = scaler.transform(X_test[numeric_features])

print(f"  AFTER  - age mean: {X_train['age'].mean():.4f}, "
      f"balance mean: {X_train['balance'].mean():.4f}")
print(f"  AFTER  - age std:  {X_train['age'].std():.4f}, "
      f"balance std:  {X_train['balance'].std():.4f}")

# --- Preprocessing Summary ---
print(f"\n  PREPROCESSING COMPLETE")
print(f"  Training samples: {X_train.shape[0]}")
print(f"  Test samples: {X_test.shape[0]}")
print(f"  Total features: {X_train.shape[1]}")
print(f"  Numeric features (scaled): {len(numeric_features)}")
print(f"  One-hot encoded features: "
      f"{X_train.shape[1] - len(numeric_features)}")


# ===========================================================
# STEP 4: Baseline Models
# ===========================================================

# --- BASELINE 1: Always predict majority class ---
# This is the absolute floor. Any real model must beat this.
# With a balanced dataset (~52/48), this gives ~52% accuracy.
print(f"\n{'=' * 60}")
print("STEP 4: BASELINE MODELS")
print("=" * 60)

print(f"\n--- BASELINE 1: Always predict majority class (no = 0) ---")
dummy_preds = np.zeros(len(y_test))
print(f"  Accuracy:  {accuracy_score(y_test, dummy_preds):.3f}")
print(f"  Precision: {precision_score(y_test, dummy_preds, zero_division=0):.3f}")
print(f"  Recall:    {recall_score(y_test, dummy_preds):.3f}")
print(f"  F1-Score:  {f1_score(y_test, dummy_preds):.3f}")
print(f"  This model NEVER predicts 'yes' — completely useless!")

# --- BASELINE 2: Logistic Regression ---
# A simple linear model with no hidden layers.
# This establishes what a basic approach can achieve.
print(f"\n--- BASELINE 2: Logistic Regression (honest, no duration) ---")
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_test)

print(f"  Accuracy:  {accuracy_score(y_test, lr_preds):.3f}")
print(f"  Precision: {precision_score(y_test, lr_preds):.3f}")
print(f"  Recall:    {recall_score(y_test, lr_preds):.3f}")
print(f"  F1-Score:  {f1_score(y_test, lr_preds):.3f}")

print(f"\n  Confusion Matrix:")
cm = confusion_matrix(y_test, lr_preds)
print(f"                  Predicted No  Predicted Yes")
print(f"  Actually No:       {cm[0][0]:>5}         {cm[0][1]:>5}")
print(f"  Actually Yes:      {cm[1][0]:>5}         {cm[1][1]:>5}")

print(f"\n  Classification Report:")
print(classification_report(y_test, lr_preds, target_names=['No', 'Yes']))

# --- Feature Importance ---
# Logistic regression learns one coefficient (weight) per feature.
# Positive coefficient = pushes prediction toward "yes"
# Negative coefficient = pushes prediction toward "no"
# Larger absolute value = more influence on the prediction
print("--- TOP INFLUENTIAL FEATURES (Logistic Regression) ---")
feature_importance = pd.Series(lr.coef_[0], index=X_train.columns)
top_positive = feature_importance.nlargest(5)
top_negative = feature_importance.nsmallest(5)

print("\nFeatures that INCREASE deposit likelihood:")
for feat, coef in top_positive.items():
    print(f"  {feat:30s} -> {coef:+.3f}")

print("\nFeatures that DECREASE deposit likelihood:")
for feat, coef in top_negative.items():
    print(f"  {feat:30s} -> {coef:+.3f}")


# ===========================================================
# SUMMARY
# ===========================================================
print(f"\n{'=' * 60}")
print("PHASE 1 SUMMARY")
print("=" * 60)
print(f"""
  Dataset: Bank Marketing ({df.shape[0]} customers, {df.shape[1]} features)
  Task:    Binary classification (deposit: yes/no)
  Target distribution: {df['deposit'].eq('yes').mean():.1%} yes / {df['deposit'].eq('no').mean():.1%} no

  Key EDA findings:
    - Students (74.7%) and retirees (66.3%) most likely to subscribe
    - Previous success = 91.3% deposit rate (strongest signal)
    - Housing loan holders less likely to subscribe

  Preprocessing:
    - Dropped 'duration' (data leakage)
    - One-hot encoded 9 categorical features -> {X_train.shape[1]} total features
    - StandardScaler fit on training set only
    - 80/20 train/test split with stratification

  Baseline performance (without duration):
    - Dummy (always no):    {accuracy_score(y_test, dummy_preds):.1%} accuracy
    - Logistic Regression:  {accuracy_score(y_test, lr_preds):.1%} accuracy, {f1_score(y_test, lr_preds):.1%} F1

  Phase 2 goal: Build a neural network that beats {accuracy_score(y_test, lr_preds):.1%} accuracy
""")
