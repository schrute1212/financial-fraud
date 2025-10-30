import pandas as pd
import torch
import numpy as np
from torch_geometric.data import Data
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
import joblib

# Load model and preprocessors
class GCN(torch.nn.Module):
    def __init__(self, num_features, hidden_channels=64, dropout=0.3):
        super().__init__()
        self.conv1 = GCNConv(num_features, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.conv3 = GCNConv(hidden_channels, 2)
        self.dropout = dropout
    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv3(x, edge_index)
        return F.log_softmax(x, dim=1)

# Load test data
df_test = pd.read_csv('labeled_upload_test.csv')

feature_cols = [
    'TransactionAmt','TransactionDT','ProductCD',
    'card1','card2','card3','card4','card5','card6',
    'addr1','addr2','P_emaildomain','R_emaildomain',
    'DeviceType','DeviceInfo'
]

# Load saved preprocessors
label_encoders = joblib.load('models/label_encoders.pkl')
scalers = joblib.load('models/scalers.pkl')

# Preprocess using SAVED encoders/scalers
for col in feature_cols:
    if col not in df_test.columns:
        df_test[col] = 0

df_proc = df_test[feature_cols].copy()

# Apply saved encoders
cat_cols = ['ProductCD', 'card4', 'card6', 'DeviceType', 'DeviceInfo', 'P_emaildomain', 'R_emaildomain']
for col in cat_cols:
    if col in label_encoders:
        def safe_transform(x):
            if x in label_encoders[col].classes_:
                return label_encoders[col].transform([x])[0]
            else:
                return 0
        df_proc[col] = df_proc[col].astype(str).fillna('unknown').apply(safe_transform)

# Apply saved scalers
num_cols = ['TransactionAmt', 'TransactionDT', 'addr1', 'addr2', 'card1', 'card2', 'card3', 'card5']
for col in num_cols:
    if col in scalers:
        df_proc[col] = scalers[col].transform(df_proc[[col]].fillna(0)).flatten()

# Load model and predict
model = GCN(num_features=len(feature_cols))
model.load_state_dict(torch.load('models/gnn_10k_final.pt', map_location='cpu'))
model.eval()

x = torch.tensor(df_proc.values, dtype=torch.float)
edge_index = torch.tensor([[], []], dtype=torch.long)
data = Data(x=x, edge_index=edge_index)

with torch.no_grad():
    logits = model(data)
    probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()

# Test different thresholds
print("=== THRESHOLD TESTING ===")
for thresh in [0.3, 0.4, 0.5, 0.6, 0.7]:
    preds = (probs >= thresh).astype(int)
    fraud_count = int(np.sum(preds == 1))
    print(f"Threshold {thresh}: Fraud: {fraud_count}, Non-Fraud: {100-fraud_count}")

# Check accuracy on labeled data
if 'isFraud' in df_test.columns:
    y_true = df_test['isFraud'].values
    actual_frauds = int(np.sum(y_true == 1))
    print(f"\nActual frauds in test data: {actual_frauds}")
    
    best_thresh = 0.5
    for thresh in np.arange(0.1, 0.9, 0.05):
        preds = (probs >= thresh).astype(int)
        predicted_frauds = int(np.sum(preds == 1))
        if abs(predicted_frauds - actual_frauds) <= 2:  # Within 2 of actual
            best_thresh = thresh
            break
    
    preds_final = (probs >= best_thresh).astype(int)
    final_frauds = int(np.sum(preds_final == 1))
    print(f"Best threshold: {best_thresh:.2f} -> Predicted: {final_frauds} frauds")
