import pandas as pd

trans = pd.read_csv('data/train_transaction.csv')
ident = pd.read_csv('data/train_identity.csv')
print(trans.head())
print(ident.head())

print(trans.shape)
print(trans.columns)
print(ident.shape)
print(ident.columns)

print(trans.isnull().mean().sort_values(ascending=False).head(20))
print(ident.isnull().mean().sort_values(ascending=False).head(20))

print(trans['isFraud'].value_counts(normalize=True))

merged = pd.merge(trans, ident, on='TransactionID', how='left')
print(merged.shape)
