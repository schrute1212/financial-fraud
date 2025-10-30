import pandas as pd
df = pd.read_csv('data/train_reduced_clean.csv')  # Or your merged+cleaned training file
# Select the same feature columns used by your model plus 'isFraud'
columns = [
    'TransactionAmt','TransactionDT','ProductCD','card1','card2','card3','card4',
    'card5','card6','addr1','addr2','P_emaildomain','R_emaildomain','DeviceType','DeviceInfo','isFraud'
]
df_test = df[columns].sample(n=100, random_state=42)  # Random 100 rows for testing/validation
df_test.to_csv('labeled_upload_test.csv', index=False)
print("Saved labeled_upload_test.csv")
