import pandas as pd
import numpy as np

# Load your original training data
df = pd.read_csv('data/train_reduced_clean.csv')

# Check current distribution
fraud_count = df[df['isFraud'] == 1].shape[0]
non_fraud_count = df[df['isFraud'] == 0].shape[0]
print(f"Original - Fraud: {fraud_count}, Non-Fraud: {non_fraud_count}")

# Separate fraud and non-fraud
df_fraud = df[df['isFraud'] == 1]
df_non_fraud = df[df['isFraud'] == 0]

# Strategy 1: UNDERSAMPLE non-fraud to match fraud (1:1 ratio)
# This is aggressive but effective for learning
df_non_fraud_sampled = df_non_fraud.sample(n=fraud_count, random_state=42)
df_balanced = pd.concat([df_fraud, df_non_fraud_sampled], ignore_index=True)

# OR Strategy 2: OVERSAMPLE fraud + undersample non-fraud (1:3 or 1:5 ratio)
# More realistic for deployment
# df_non_fraud_sampled = df_non_fraud.sample(n=fraud_count * 3, random_state=42)
# df_balanced = pd.concat([df_fraud, df_non_fraud_sampled], ignore_index=True)

# Shuffle
df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"Balanced - Fraud: {df_balanced[df_balanced['isFraud']==1].shape[0]}, Non-Fraud: {df_balanced[df_balanced['isFraud']==0].shape[0]}")

# Save balanced dataset
df_balanced.to_csv('train_balanced.csv', index=False)
print("Saved: train_balanced.csv")
