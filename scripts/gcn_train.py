import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import numpy as np
import joblib

print("Loading 10k balanced data...")
df = pd.read_csv('train_10k_balanced.csv')

feature_cols = [
    'TransactionAmt','TransactionDT','ProductCD',
    'card1','card2','card3','card4','card5','card6',
    'addr1','addr2','P_emaildomain','R_emaildomain',
    'DeviceType','DeviceInfo'
]

print("Preprocessing...")
# Handle missing columns
for col in feature_cols:
    if col not in df.columns:
        df[col] = 0

df = df[feature_cols + ['isFraud']].copy()

# Encode categoricals and SAVE encoders
cat_cols = ['ProductCD', 'card4', 'card6', 'DeviceType', 'DeviceInfo', 'P_emaildomain', 'R_emaildomain']
label_encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str).fillna('unknown'))
    label_encoders[col] = le

# Scale numerics and SAVE scalers
num_cols = ['TransactionAmt', 'TransactionDT', 'addr1', 'addr2', 'card1', 'card2', 'card3', 'card5']
scalers = {}
for col in num_cols:
    scaler = StandardScaler()
    df[col] = scaler.fit_transform(df[[col]].fillna(0))
    scalers[col] = scaler

# Save preprocessors
import os
os.makedirs('models', exist_ok=True)
joblib.dump(label_encoders, 'models/label_encoders.pkl')
joblib.dump(scalers, 'models/scalers.pkl')
print("Saved preprocessors!")

X = df[feature_cols].values
y = df['isFraud'].values

# Create PyG data
edge_index = torch.tensor([[], []], dtype=torch.long)
x = torch.tensor(X, dtype=torch.float)
y = torch.tensor(y, dtype=torch.long)
data = Data(x=x, edge_index=edge_index, y=y)

# Train/val split
train_mask = torch.zeros(len(y), dtype=torch.bool)
val_mask = torch.zeros(len(y), dtype=torch.bool)
train_idx, val_idx = train_test_split(range(len(y)), test_size=0.2, stratify=y, random_state=42)
train_mask[train_idx] = True
val_mask[val_idx] = True

# Model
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

model = GCN(num_features=len(feature_cols), hidden_channels=64)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=5e-4)

print("Training...")
model.train()
for epoch in range(200):
    optimizer.zero_grad()
    out = model(data)
    loss = F.nll_loss(out[train_mask], y[train_mask])
    loss.backward()
    optimizer.step()
    
    if epoch % 20 == 0:
        model.eval()
        with torch.no_grad():
            val_out = model(data)
            val_acc = (val_out[val_mask].argmax(dim=1) == y[val_mask]).float().mean()
            fraud_mask = y[val_mask] == 1
            fraud_recall = (val_out[val_mask].argmax(dim=1)[fraud_mask] == 1).float().mean() if fraud_mask.sum() > 0 else 0
        print(f"Epoch {epoch}, Loss: {loss:.4f}, Val Acc: {val_acc:.4f}, Fraud Recall: {fraud_recall:.4f}")
        model.train()

torch.save(model.state_dict(), 'models/gnn_10k_final.pt')
print("Saved: gnn_10k_final.pt")
