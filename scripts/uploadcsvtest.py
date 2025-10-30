import pandas as pd

# Use your test_transaction and test_identity files
trans = pd.read_csv('data/test_transaction.csv')
ident = pd.read_csv('data/test_identity.csv')

df_test = pd.merge(trans, ident, on='TransactionID', how='left')

# Define your required features in exact order
feature_cols = [
    'TransactionAmt', 'TransactionDT', 'ProductCD',
    'card1', 'card2', 'card3', 'card4', 'card5', 'card6',
    'addr1', 'addr2', 'P_emaildomain', 'R_emaildomain',
    'DeviceType', 'DeviceInfo'
]

# If any column is missing, add it with NaN or a default value (e.g. 0)
for col in feature_cols:
    if col not in df_test.columns:
        df_test[col] = 0

df_out = df_test[feature_cols].head(100)  # use more rows if you like

df_out.to_csv('upload_test_template.csv', index=False)
print("Saved: upload_test_template.csv for upload to your dash.")
