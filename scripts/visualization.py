import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

# Load your reduced cleaned dataset
df = pd.read_csv('data/train_reduced_clean.csv')

# Select 100 unique card1 users for visualization
sample_users = df['card1'].dropna().unique()[:100]
df_vis = df[df['card1'].isin(sample_users)].reset_index(drop=True)

# Initialize graph
G_vis = nx.Graph()

# Add nodes with fraud label as attribute
for idx, row in df_vis.iterrows():
    G_vis.add_node(idx, isFraud=row['isFraud'])

# Connect nodes of same user based on card1
for user in df_vis['card1'].unique():
    indices = df_vis.index[df_vis['card1'] == user].tolist()
    for i in range(len(indices)):
        for j in range(i+1, len(indices)):
            G_vis.add_edge(indices[i], indices[j], type='card1')

# Visualization
colors = ['red' if G_vis.nodes[n]['isFraud'] else 'blue' for n in G_vis.nodes()]

plt.figure(figsize=(12, 8))
pos = nx.spring_layout(G_vis, seed=42)  # Position nodes for clarity
nx.draw(G_vis, pos, node_color=colors, with_labels=False, node_size=50, edge_color='gray', alpha=0.6)
plt.title('Transaction Graph Visualization for 100 Users')
plt.show()
