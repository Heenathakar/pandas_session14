
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Load loan dataset
df = pd.read_csv('loan_applications.csv')

# 2. Take a random sample of 500 rows
sample_df = df.sample(n=500, random_state=42)

# 3. Create pairplot
g = sns.pairplot(
    data=sample_df,
    vars=[
        'age',
        'monthly_income_inr',
        'loan_amount_inr',
        'credit_score'
    ],
    hue='defaulted'
)

g.figure.suptitle('Loan Applications Multivariate Analysis', y=1.02)
g.savefig('loan_pairplot.png')
plt.show()

# 4. Calculate correlation matrix
corr_matrix = df.corr(numeric_only=True)

# 5. Draw correlation heatmap
plt.figure(figsize=(10, 7))

sns.heatmap(
    corr_matrix,
    annot=True,
    fmt='.2f',
    cmap='coolwarm',
    vmin=-1,
    vmax=1
)

plt.title('Loan Applications Correlation Heatmap')
plt.tight_layout()
plt.savefig('loan_heatmap.png')
plt.show()

# 6. Calculate evidence using pandas

overall_default_rate = df['defaulted'].mean() * 100

avg_income_defaulted = df.loc[
    df['defaulted'] == 1, 'monthly_income_inr'
].mean()

avg_income_non_defaulted = df.loc[
    df['defaulted'] == 0, 'monthly_income_inr'
].mean()

credit_corr = df['credit_score'].corr(df['defaulted'])

employment_rates = df.groupby('employment')['defaulted'].mean()
highest_employment = employment_rates.idxmax()
highest_employment_rate = employment_rates.max() * 100

city_rates = df.groupby('city_tier')['defaulted'].mean()
highest_city = city_rates.idxmax()
highest_city_rate = city_rates.max() * 100

# 7. Build EDA findings with five rows
eda_findings = pd.DataFrame({
    'finding': [
        'Overall default rate',
        'Average income of defaulters vs non-defaulters',
        'Credit score and default correlation',
        'Employment group with highest default rate',
        'City tier with highest default rate'
    ],
    'evidence': [
        f'Overall default rate is {overall_default_rate:.2f}%.',
        f'Average income: defaulters ₹{avg_income_defaulted:.2f}, non-defaulters ₹{avg_income_non_defaulted:.2f}.',
        f'Credit score correlation with defaulted is {credit_corr:.3f}.',
        f'{highest_employment} has the highest default rate at {highest_employment_rate:.2f}%.',
        f'City tier {highest_city} has the highest default rate at {highest_city_rate:.2f}%.'
    ]
})

# 8. Print findings
print("EDA FINDINGS")
print(eda_findings)

# 9. Save findings CSV
eda_findings.to_csv('loan_eda_findings.csv', index=False)

print("\nEDA findings saved successfully!")
