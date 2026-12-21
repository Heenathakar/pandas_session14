1.
<p>Generate 1,500 loan applications for a fictional NBFC in a notebook named 'loan_eda.ipynb' with seed 42: age 21 to 60, monthly_income_inr 15000 to 150000, loan_amount_inr 50000 to 800000, tenure_months (12, 24, 36, 48 or 60), employment (Salaried, Self-employed, Business), city_tier 1 to 3, credit_score 550 to 850. Add `defaulted` as 1 with probability 0.05, plus 0.15 if credit_score is below 650 and 0.10 if the loan exceeds 10 times monthly income. Save 'loan_applications.csv'.</p>

import pandas as pd
import numpy as np

# 1. Set random seed
np.random.seed(42)

# 2. Number of loan applications
n = 1500

# 3. Generate loan application data
age = np.random.randint(21, 61, n)

monthly_income_inr = np.random.randint(15000, 150001, n)

loan_amount_inr = np.random.randint(50000, 800001, n)

tenure_months = np.random.choice(
    [12, 24, 36, 48, 60],
    n
)

employment = np.random.choice(
    ['Salaried', 'Self-employed', 'Business'],
    n
)

city_tier = np.random.randint(1, 4, n)

credit_score = np.random.randint(550, 851, n)

# 4. Calculate default probability
default_probability = (
    0.05
    + 0.15 * (credit_score < 650)
    + 0.10 * (loan_amount_inr > 10 * monthly_income_inr)
)

# 5. Generate defaulted column
defaulted = np.random.binomial(1, default_probability)

# 6. Create DataFrame
df = pd.DataFrame({
    'age': age,
    'monthly_income_inr': monthly_income_inr,
    'loan_amount_inr': loan_amount_inr,
    'tenure_months': tenure_months,
    'employment': employment,
    'city_tier': city_tier,
    'credit_score': credit_score,
    'defaulted': defaulted
})

# 7. Save CSV file
df.to_csv('loan_applications.csv', index=False)

# 8. Display results
print("First 5 loan applications:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nDefault distribution:")
print(df['defaulted'].value_counts())

print("\nCSV file saved successfully!")
