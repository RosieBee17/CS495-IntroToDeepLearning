import pandas as pd
import matplotlib.pyplot as plt

# ============================================
# STEP 2: Exploratory Data Analysis (EDA)
# ============================================

# Load the dataset (update this path to match your local file location)
df = pd.read_csv('bank.csv')

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('EDA: How Features Relate to Term Deposit Subscription', fontsize=16, y=1.02)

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
df[df['deposit'] == 'yes']['age'].hist(ax=ax, bins=30, alpha=0.6, label='Yes', color='#1D9E75')
df[df['deposit'] == 'no']['age'].hist(ax=ax, bins=30, alpha=0.6, label='No', color='#E24B4A')
ax.set_title('Age Distribution by Deposit')
ax.set_xlabel('Age')
ax.legend()

# --- Plot 3: Balance distribution by deposit ---
ax = axes[0, 2]
df[df['deposit'] == 'yes']['balance'].hist(ax=ax, bins=50, alpha=0.6, label='Yes', color='#1D9E75', range=(-2000, 10000))
df[df['deposit'] == 'no']['balance'].hist(ax=ax, bins=50, alpha=0.6, label='No', color='#E24B4A', range=(-2000, 10000))
ax.set_title('Balance Distribution by Deposit')
ax.set_xlabel('Balance')
ax.legend()

# --- Plot 4: Deposit rate by job ---
ax = axes[1, 0]
job_deposit = df.groupby('job')['deposit'].apply(lambda x: (x == 'yes').mean()).sort_values(ascending=True)
job_deposit.plot(kind='barh', ax=ax, color='#534AB7')
ax.set_title('Deposit Rate by Job')
ax.set_xlabel('Proportion saying Yes')
ax.axvline(x=df['deposit'].eq('yes').mean(), color='red', linestyle='--', alpha=0.7, label='Overall avg')
ax.legend()

# --- Plot 5: Housing loan effect ---
ax = axes[1, 1]
housing_deposit = df.groupby('housing')['deposit'].value_counts(normalize=True).unstack()
housing_deposit.plot(kind='bar', ax=ax, color=colors)
ax.set_title('Deposit by Housing Loan Status')
ax.set_ylabel('Proportion')
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
ax.legend(title='Deposit')

# --- Plot 6: Previous outcome effect ---
ax = axes[1, 2]
pout_deposit = df.groupby('poutcome')['deposit'].apply(lambda x: (x == 'yes').mean()).sort_values(ascending=True)
pout_deposit.plot(kind='barh', ax=ax, color='#D85A30')
ax.set_title('Deposit Rate by Previous Outcome')
ax.set_xlabel('Proportion saying Yes')
ax.axvline(x=df['deposit'].eq('yes').mean(), color='red', linestyle='--', alpha=0.7, label='Overall avg')
ax.legend()

plt.tight_layout()
plt.savefig('eda_visualizations.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================
# Print key insights
# ============================================
print("\n" + "=" * 50)
print("KEY INSIGHTS FROM EDA")
print("=" * 50)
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

