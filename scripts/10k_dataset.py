import pandas as pd
import numpy as np

print("Creating 10k balanced dataset...")

# Load your original training data
trans = pd.read_csv('data/train_transaction.csv')
ident = pd.read_csv('data/train_identity.csv')
df = pd.merge(trans, ident, on='TransactionID', how='left')

print(f"Original data: {len(df)} rows")

# Separate fraud and non-fraud
df_fraud = df[df['isFraud'] == 1]
df_non_fraud = df[df['isFraud'] == 0]

fraud_count = len(df_fraud)
print(f"Original - Fraud: {fraud_count}, Non-Fraud: {len(df_non_fraud)}")

# Create balanced 10k dataset: 5k fraud + 5k non-fraud
if fraud_count >= 5000:
    df_fraud_sample = df_fraud.sample(n=5000, random_state=42)
else:
    # If not enough frauds, oversample them
    df_fraud_sample = df_fraud.sample(n=5000, replace=True, random_state=42)

df_non_fraud_sample = df_non_fraud.sample(n=5000, random_state=42)

# Combine and shuffle
df_balanced = pd.concat([df_fraud_sample, df_non_fraud_sample], ignore_index=True)
df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"Balanced dataset - Fraud: {df_balanced['isFraud'].sum()}, Non-Fraud: {(df_balanced['isFraud']==0).sum()}")

# Save
df_balanced.to_csv('train_10k_balanced.csv', index=False)
print("Saved: train_10k_balanced.csv")
