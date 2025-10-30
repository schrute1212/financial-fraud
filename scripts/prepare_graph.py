import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

df = pd.read_csv("data/train_reduced_clean.csv").reset_index(drop=True)

cat_cols = ['ProductCD', 'card4', 'card6', 'DeviceType', 'DeviceInfo', 'P_emaildomain', 'R_emaildomain']
for col in cat_cols:
    df[col] = LabelEncoder().fit_transform(df[col].astype(str))

num_cols = ['TransactionAmt', 'TransactionDT', 'addr1', 'addr2', 'card1', 'card2', 'card3', 'card5']
df[num_cols] = StandardScaler().fit_transform(df[num_cols])

drop_cols = [col for col in ['TransactionID', 'isFraud'] if col in df.columns]
node_features = df.drop(drop_cols, axis=1).values


labels = df['isFraud'].values

edge_index = []
card1_map = {}
for idx, user in enumerate(df['card1']):
    card1_map.setdefault(user, []).append(idx)
for nodes in card1_map.values():
    if len(nodes) > 1:
        for i in range(len(nodes)):
            for j in range(i+1, len(nodes)):
                edge_index.append([nodes[i], nodes[j]])
                edge_index.append([nodes[j], nodes[i]])
edge_index = np.array(edge_index).T  # [2, num_edges]

import torch
from torch_geometric.data import Data
data = Data(
    x = torch.tensor(node_features, dtype=torch.float),
    edge_index = torch.tensor(edge_index, dtype=torch.long),
    y = torch.tensor(labels, dtype=torch.long)
)
torch.save(data, 'data/gnn_data.pt')
print("Graph data prepared and saved for training.")
