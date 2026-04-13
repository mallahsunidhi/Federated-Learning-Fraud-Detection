from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import torch

def evaluate(model, dataloader, threshold=0.9):
    model.eval()
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for X, y in dataloader:
            logits = model(X)

            # 🔥 convert logits → probability
            probs = torch.sigmoid(logits)

            predicted = (probs > threshold).float()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
    
    # flatten
    all_preds = [int(x) for x in all_preds]
    all_labels = [int(x) for x in all_labels]
    
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    
    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1)
    }