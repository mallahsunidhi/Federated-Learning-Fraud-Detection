import torch
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from model.model import FraudModel

# -------- LOAD TEST DATA --------
def load_test_data(path):
    df = pd.read_csv(path)

    drop_cols = ["Time", "Unnamed: 0"]
    for col in drop_cols:
        if col in df.columns:
            df = df.drop(columns=[col])

    X = df.drop(columns=["Class"]).values
    y = df["Class"].values

    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32)

    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset, batch_size=32, shuffle=False)

    return loader


# -------- LOAD MODEL --------
def load_model():
    model = FraudModel(input_dim=29)
    model.load_state_dict(torch.load("global_model.pth"))
    model.eval()
    return model


# -------- EVALUATE AT DIFFERENT THRESHOLDS --------
def evaluate_thresholds(model, dataloader, thresholds= [0.9]):
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for X, y in dataloader:
            outputs = model(X).squeeze()
            all_probs.extend(outputs.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    all_labels = [int(x) for x in all_labels]

    print("\n📊 THRESHOLD TUNING RESULTS\n")

    for threshold in thresholds:
        preds = [1 if prob > threshold else 0 for prob in all_probs]

        accuracy = accuracy_score(all_labels, preds)
        precision = precision_score(all_labels, preds, zero_division=0)
        recall = recall_score(all_labels, preds, zero_division=0)
        f1 = f1_score(all_labels, preds, zero_division=0)

        print(f"Threshold : {threshold}")
        print(f"Accuracy  : {accuracy:.4f}")
        print(f"Precision : {precision:.4f}")
        print(f"Recall    : {recall:.4f}")
        print(f"F1 Score  : {f1:.4f}")
        print("-" * 40)


# -------- MAIN --------
if __name__ == "__main__":
    test_loader = load_test_data("data/test_data.csv")
    model = load_model()
    evaluate_thresholds(model, test_loader)