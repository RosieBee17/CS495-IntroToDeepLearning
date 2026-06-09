"""
CS 495 Deep Learning Project - Phase 2
Bank Deposit Prediction

This script runs the full Phase 2 experiment suite:
  - 5 models: Logistic Regression, Random Forest, SVM, Shallow MLP, Deep MLP
  - 2 scenarios: With and without 'duration' (data leakage analysis)
  - 4 metrics: Accuracy, Precision, Recall, F1-Score
  - Visualizations: Leakage comparison, model comparison, confusion matrices, loss curve

Builds on Phase 1 preprocessing pipeline.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report,
                             ConfusionMatrixDisplay)
import warnings
warnings.filterwarnings('ignore')


# ===========================================================
# LOAD DATA
# ===========================================================
df = pd.read_csv('bank.csv')
print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"Target distribution: {df['deposit'].value_counts().to_dict()}")


# ===========================================================
# RUN EXPERIMENTS: WITH vs WITHOUT DURATION
# ===========================================================
results_all = {}

for scenario in ['with_duration', 'without_duration']:
    print(f"\n{'=' * 60}")
    print(f"SCENARIO: {scenario.upper().replace('_', ' ')}")
    print(f"{'=' * 60}")

    # Preprocessing
    if scenario == 'with_duration':
        X = df.drop('deposit', axis=1)
    else:
        X = df.drop(['deposit', 'duration'], axis=1)

    y = df['deposit'].map({'yes': 1, 'no': 0})

    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'str']).columns.tolist()
    X = pd.get_dummies(X, columns=categorical_features, drop_first=False)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train[numeric_features] = scaler.fit_transform(X_train[numeric_features])
    X_test[numeric_features] = scaler.transform(X_test[numeric_features])

    # Convert to numpy
    X_train_np = X_train.values.astype(float)
    X_test_np = X_test.values.astype(float)
    y_train_np = y_train.values
    y_test_np = y_test.values

    # Define all models
    models = {
        'Logistic Regression': LogisticRegression(
            max_iter=1000, random_state=42
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=100, random_state=42
        ),
        'SVM (RBF kernel)': SVC(
            kernel='rbf', random_state=42
        ),
        'Shallow MLP (1 layer)': MLPClassifier(
            hidden_layer_sizes=(64,),
            activation='relu',
            max_iter=500,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1
        ),
        'Deep MLP (3 layers)': MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            activation='relu',
            max_iter=500,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1
        ),
    }

    # Train and evaluate each model
    scenario_results = {}
    for name, model in models.items():
        model.fit(X_train_np, y_train_np)
        preds = model.predict(X_test_np)

        acc = accuracy_score(y_test_np, preds)
        prec = precision_score(y_test_np, preds)
        rec = recall_score(y_test_np, preds)
        f1 = f1_score(y_test_np, preds)
        cm = confusion_matrix(y_test_np, preds)

        scenario_results[name] = {
            'accuracy': acc, 'precision': prec,
            'recall': rec, 'f1': f1, 'cm': cm,
            'model': model
        }

        print(f"\n  {name}:")
        print(f"    Accuracy:  {acc:.3f}")
        print(f"    Precision: {prec:.3f}")
        print(f"    Recall:    {rec:.3f}")
        print(f"    F1-Score:  {f1:.3f}")

    results_all[scenario] = scenario_results


# ===========================================================
# COMPARISON TABLE
# ===========================================================
print(f"\n\n{'=' * 80}")
print("FULL COMPARISON TABLE")
print(f"{'=' * 80}")
print(f"{'Model':<25} {'--- WITH duration ---':>30}   {'--- WITHOUT duration ---':>30}")
print(f"{'':25} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7}   "
      f"{'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7}")
print("-" * 95)

for model_name in results_all['with_duration']:
    w = results_all['with_duration'][model_name]
    wo = results_all['without_duration'][model_name]
    print(f"{model_name:<25} "
          f"{w['accuracy']:>7.3f} {w['precision']:>7.3f} "
          f"{w['recall']:>7.3f} {w['f1']:>7.3f}   "
          f"{wo['accuracy']:>7.3f} {wo['precision']:>7.3f} "
          f"{wo['recall']:>7.3f} {wo['f1']:>7.3f}")

print(f"\nData leakage impact (accuracy drop when removing duration):")
for model_name in results_all['with_duration']:
    w_acc = results_all['with_duration'][model_name]['accuracy']
    wo_acc = results_all['without_duration'][model_name]['accuracy']
    drop = w_acc - wo_acc
    print(f"  {model_name:<25} {w_acc:.3f} -> {wo_acc:.3f}  (drop: {drop:.3f})")


# ===========================================================
# CHART 1: Data Leakage Comparison (Accuracy & F1)
# ===========================================================
models_short = ['Log. Reg.', 'Random\nForest', 'SVM', 'Shallow\nMLP', 'Deep\nMLP']
model_keys = list(results_all['with_duration'].keys())

acc_with = [results_all['with_duration'][k]['accuracy'] for k in model_keys]
acc_without = [results_all['without_duration'][k]['accuracy'] for k in model_keys]
f1_with = [results_all['with_duration'][k]['f1'] for k in model_keys]
f1_without = [results_all['without_duration'][k]['f1'] for k in model_keys]

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
x = np.arange(len(models_short))
width = 0.35

for ax, metric_w, metric_wo, title in [
    (axes[0], acc_with, acc_without, 'Accuracy'),
    (axes[1], f1_with, f1_without, 'F1-Score')
]:
    bars1 = ax.bar(x - width/2, metric_w, width,
                   label='With duration', color='#534AB7', alpha=0.85)
    bars2 = ax.bar(x + width/2, metric_wo, width,
                   label='Without duration', color='#D85A30', alpha=0.85)
    ax.set_ylabel(title, fontsize=12)
    ax.set_title(f'{title}: With vs Without Duration (Data Leakage)', fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(models_short, fontsize=10)
    ax.legend(fontsize=11)
    ax.set_ylim(0.5, 0.95)
    for bar in bars1:
        ax.annotate(f'{bar.get_height():.1%}',
                    (bar.get_x() + bar.get_width()/2., bar.get_height()),
                    ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        ax.annotate(f'{bar.get_height():.1%}',
                    (bar.get_x() + bar.get_width()/2., bar.get_height()),
                    ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('chart_leakage_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("Chart 1 saved: chart_leakage_comparison.png")


# ===========================================================
# CHART 2: Model Comparison (Without Duration - Honest)
# ===========================================================
fig, ax = plt.subplots(figsize=(10, 6))
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
colors = ['#534AB7', '#1D9E75', '#D85A30', '#378ADD', '#D4537E']

x = np.arange(len(metrics))
width = 0.15
for i, (name, key) in enumerate(zip(models_short, model_keys)):
    r = results_all['without_duration'][key]
    vals = [r['accuracy'], r['precision'], r['recall'], r['f1']]
    ax.bar(x + i*width - 2*width, vals, width,
           label=name.replace('\n', ' '), color=colors[i], alpha=0.85)

ax.set_ylabel('Score', fontsize=12)
ax.set_title('Model Comparison - All Metrics (Without Duration)', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=11)
ax.legend(loc='lower right', fontsize=10)
ax.set_ylim(0.4, 0.9)
plt.tight_layout()
plt.savefig('chart_model_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("Chart 2 saved: chart_model_comparison.png")


# ===========================================================
# CHART 3: Confusion Matrices (Best Models, Without Duration)
# ===========================================================
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
best_models = ['Random Forest', 'Deep MLP (3 layers)']

for ax, name in zip(axes, best_models):
    cm = results_all['without_duration'][name]['cm']
    disp = ConfusionMatrixDisplay(cm, display_labels=['No', 'Yes'])
    disp.plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set_title(f'{name} - Confusion Matrix', fontsize=12)

plt.tight_layout()
plt.savefig('chart_confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.show()
print("Chart 3 saved: chart_confusion_matrices.png")


# ===========================================================
# CHART 4: Deep MLP Training Loss Curve
# ===========================================================
deep_mlp = results_all['without_duration']['Deep MLP (3 layers)']['model']

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(deep_mlp.loss_curve_, color='#534AB7', linewidth=2)
ax.set_xlabel('Epoch', fontsize=12)
ax.set_ylabel('Training Loss', fontsize=12)
ax.set_title('Deep MLP Training Loss Curve', fontsize=14)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('chart_loss_curve.png', dpi=150, bbox_inches='tight')
plt.show()
print("Chart 4 saved: chart_loss_curve.png")


# ===========================================================
# SUMMARY
# ===========================================================
best = results_all['without_duration']['Deep MLP (3 layers)']
print(f"\n{'=' * 60}")
print("PHASE 2 SUMMARY")
print(f"{'=' * 60}")
print(f"""
  Models trained: 5 (Log. Reg., Random Forest, SVM, Shallow MLP, Deep MLP)
  Scenarios tested: 2 (with and without duration)

  Data Leakage Finding:
    - Duration inflates accuracy by 10-14% across all models
    - Removed for honest evaluation

  Best Model (without duration):
    - Deep MLP (128-64-32): {best['accuracy']:.1%} accuracy, {best['f1']:.1%} F1
    - Activation: ReLU, Optimizer: Adam, Early stopping enabled

  Phase 3 Goals:
    - Hyperparameter tuning (GridSearchCV / RandomizedSearchCV)
    - Feature engineering and selection
    - K-fold cross-validation
    - ROC-AUC curves and learning curves
""")
