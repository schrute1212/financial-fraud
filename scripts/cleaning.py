import pandas as pd

# Load data
trans = pd.read_csv('data/train_transaction.csv')
ident = pd.read_csv('data/train_identity.csv')

# Merge the datasets
merged = pd.merge(trans, ident, on='TransactionID', how='left')

# Continue with your cleaning code
high_na = merged.columns[merged.isnull().mean() > 0.90]
merged_clean = merged.drop(columns=high_na)

# Fill missing values
for col in merged_clean.select_dtypes(include='number').columns:
    merged_clean[col] = merged_clean[col].fillna(merged_clean[col].median())
for col in merged_clean.select_dtypes(include='object').columns:
    merged_clean[col] = merged_clean[col].fillna(merged_clean[col].mode()[0])

# Encode categoricals
from sklearn.preprocessing import LabelEncoder
for col in merged_clean.select_dtypes(include='object').columns:
    le = LabelEncoder()
    merged_clean[col] = le.fit_transform(merged_clean[col].astype(str))

# Save cleaned file
merged_clean.to_csv('data/train_merged_clean.csv', index=False)
