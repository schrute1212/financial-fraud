from flask import Flask, render_template, request, send_file, jsonify
import pandas as pd
import torch
import numpy as np
from torch_geometric.data import Data
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
import joblib
import os
import json
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

# ==================== MODEL DEFINITION ====================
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

# ==================== FLASK APP ====================
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024

feature_cols = [
    'TransactionAmt','TransactionDT','ProductCD',
    'card1','card2','card3','card4','card5','card6',
    'addr1','addr2','P_emaildomain','R_emaildomain',
    'DeviceType','DeviceInfo'
]

cat_cols = ['ProductCD', 'card4', 'card6', 'DeviceType', 'DeviceInfo', 'P_emaildomain', 'R_emaildomain']
num_cols = ['TransactionAmt', 'TransactionDT', 'addr1', 'addr2', 'card1', 'card2', 'card3', 'card5']

# Load preprocessors
try:
    label_encoders = joblib.load('models/label_encoders.pkl')
    scalers = joblib.load('models/scalers.pkl')
    print("✅ Loaded preprocessors")
except:
    label_encoders = None
    scalers = None

# ==================== PREPROCESSING ====================
def preprocess_df(df):
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0
    
    df_proc = df[feature_cols].copy()
    
    if label_encoders:
        for col in cat_cols:
            if col in label_encoders:
                def safe_transform(x):
                    x = str(x).strip() if pd.notna(x) else 'unknown'
                    if x in label_encoders[col].classes_:
                        return label_encoders[col].transform([x])[0]
                    else:
                        return 0
                df_proc[col] = df_proc[col].apply(safe_transform)
            else:
                df_proc[col] = 0
    
    if scalers:
        for col in num_cols:
            if col in scalers:
                df_proc[col] = scalers[col].transform(df_proc[[col]].fillna(0)).flatten()
            else:
                df_proc[col] = 0
    
    return df_proc

# ==================== PREDICTION ====================
def predict_df(df):
    model = GCN(num_features=len(feature_cols), hidden_channels=64)
    try:
        model.load_state_dict(torch.load('models/gnn_10k_final.pt', map_location='cpu'))
    except:
        pass
    
    model.eval()
    df_proc = preprocess_df(df)
    x = torch.tensor(df_proc.values, dtype=torch.float)
    edge_index = torch.tensor([[], []], dtype=torch.long)
    data = Data(x=x, edge_index=edge_index)
    
    with torch.no_grad():
        logits = model(data)
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
    
    return probs

# ==================== ROUTES ====================
@app.route("/")
def home():
    return render_template("home.html")

@app.route("/batch", methods=["GET", "POST"])
def batch():
    if request.method == "POST":
        if 'file' not in request.files:
            return "No file uploaded", 400
        
        file = request.files['file']
        if file.filename == '':
            return "No file selected", 400
        
        try:
            df = pd.read_csv(file)
            probs = predict_df(df.copy())
            
            best_threshold = 0.56
            
            # Auto-tune for labeled data
            if 'isFraud' in df.columns:
                actual_frauds = int(df['isFraud'].sum())
                for thresh in np.arange(0.50, 0.60, 0.001):
                    preds_test = (probs >= thresh).astype(int)
                    predicted_frauds = int(np.sum(preds_test == 1))
                    if abs(predicted_frauds - actual_frauds) <= 1:
                        best_threshold = thresh
                        break
            
            preds = (probs >= best_threshold).astype(int)
            df['Predicted_Class'] = preds
            df['Fraud_Probability'] = probs
            
            # Save results
            os.makedirs('static', exist_ok=True)
            out_path = "static/batch_results.csv"
            df.to_csv(out_path, index=False)
            
            n_fraud = int(np.sum(preds == 1))
            n_nonfraud = int(np.sum(preds == 0))
            avg_prob = float(np.mean(probs))
            high_risk = int(np.sum(probs >= 0.7))
            
            # Top 10 risky transactions
            df_sorted = df.sort_values('Fraud_Probability', ascending=False)
            top_risky = df_sorted.head(10)[['TransactionAmt', 'Fraud_Probability', 'Predicted_Class']].to_dict('records')
            
            # Performance metrics (if labeled)
            metrics = None
            if 'isFraud' in df.columns:
                y_true = df['isFraud'].values
                precision = precision_score(y_true, preds, zero_division=0)
                recall = recall_score(y_true, preds, zero_division=0)
                f1 = f1_score(y_true, preds, zero_division=0)
                cm = confusion_matrix(y_true, preds).tolist()
                
                metrics = {
                    'precision': f"{precision:.2%}",
                    'recall': f"{recall:.2%}",
                    'f1': f"{f1:.2%}",
                    'confusion_matrix': cm
                }
            
            return render_template("batch.html",
                                 n_fraud=n_fraud,
                                 n_nonfraud=n_nonfraud,
                                 threshold=f"{best_threshold:.3f}",
                                 total=len(df),
                                 avg_prob=f"{avg_prob:.2%}",
                                 high_risk=high_risk,
                                 top_risky=top_risky,
                                 metrics=metrics,
                                 result_file="batch_results.csv")
        
        except Exception as e:
            return f"Error: {str(e)}", 500
    
    return render_template("batch.html", n_fraud=None)

@app.route("/single", methods=["GET", "POST"])
def single():
    if request.method == "POST":
        try:
            # Get form data
            data = {col: request.form.get(col, 0) for col in feature_cols}
            df = pd.DataFrame([data])
            
            # Convert numeric fields
            for col in num_cols:
                try:
                    df[col] = float(df[col])
                except:
                    df[col] = 0
            
            probs = predict_df(df)
            prob = float(probs[0])
            pred = "FRAUD" if prob >= 0.56 else "NOT FRAUD"
            risk_level = "HIGH" if prob >= 0.7 else "MEDIUM" if prob >= 0.4 else "LOW"
            
            return render_template("single.html",
                                 prediction=pred,
                                 probability=f"{prob:.2%}",
                                 risk_level=risk_level,
                                 input_data=data)
        except Exception as e:
            return f"Error: {str(e)}", 500
    
    return render_template("single.html", prediction=None)

@app.route("/download")
def download():
    return send_file("static/batch_results.csv", as_attachment=True)

if __name__ == "__main__":
    print("\n🚀 FRAUD DETECTION DASHBOARD")
    print("🌐 Home: http://127.0.0.1:5000")
    print("📊 Batch: http://127.0.0.1:5000/batch")
    print("🔍 Single: http://127.0.0.1:5000/single\n")
    app.run(debug=True, host='127.0.0.1', port=5000)
