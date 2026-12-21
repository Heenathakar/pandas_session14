2.
<p>Run the univariate analysis: print `describe()` for the numeric columns and normalised `value_counts()` for the categorical ones, then draw a 2x3 grid of histograms for six numeric columns and a 1x3 row of `countplot`s for employment, city_tier and defaulted. Save them as 'loan_numeric.png' and 'loan_categorical.png'.</p>


  
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Load loan dataset
df = pd.read_csv('loan_applications.csv')

# 2. Numeric columns
numeric_cols = [
    'age',
    'monthly_income_inr',
    'loan_amount_inr',
    'tenure_months',
    'credit_score',
    'city_tier'
]

# 3. Print descriptive statistics
print("NUMERIC COLUMN DESCRIPTION")
print(df[numeric_cols].describe())

# 4. Categorical columns
categorical_cols = ['employment', 'city_tier', 'defaulted']

# 5. Print normalised value counts
print("\nNORMALISED VALUE COUNTS")

for col in categorical_cols:
    print(f"\n{col}:")
    print(df[col].value_counts(normalize=True))

# 6. Create 2x3 histogram grid
fig, ax = plt.subplots(2, 3, figsize=(14, 8))

for i, col in enumerate(numeric_cols):
    sns.histplot(data=df, x=col, bins=20, kde=True, ax=ax[i//3, i%3])
    ax[i//3, i%3].set_title(f'Distribution of {col}')

plt.tight_layout()
plt.savefig('loan_numeric.png')
plt.show()

# 7. Create 1x3 countplot grid
fig, ax = plt.subplots(1, 3, figsize=(15, 5))

for i, col in enumerate(categorical_cols):
    sns.countplot(data=df, x=col, ax=ax[i])
    ax[i].set_title(f'Count of {col}')
    ax[i].tick_params(axis='x', rotation=20)

plt.tight_layout()
plt.savefig('loan_categorical.png')
plt.show()

print("\nBoth charts saved successfully!")
