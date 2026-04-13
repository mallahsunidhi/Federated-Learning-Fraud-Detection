import torch

from model.model import FraudModel
from utils.data_loader import get_dataloader
from utils.train_utils import get_loss, get_optimizer
from utils.train import train
from utils.evaluate import evaluate

# -------- LOAD DATA --------
train_loader = get_dataloader("data/train_data.csv")
test_loader = get_dataloader("data/test_data.csv")

# -------- INITIALIZE MODEL --------
input_dim = 29
model = FraudModel(input_dim)

# -------- COMPUTE CLASS WEIGHT FROM TRAIN DATA --------
all_labels = []

for _, y in train_loader:
    all_labels.append(y)

y_train = torch.cat(all_labels)

normal_count = (y_train == 0).sum()
fraud_count = (y_train == 1).sum()

if fraud_count == 0:
    fraud_count = torch.tensor(1)

# same tuning logic you used for FL
pos_weight = torch.tensor([(normal_count / fraud_count) * 0.3], dtype=torch.float32)

# -------- LOSS & OPTIMIZER --------
loss_fn = get_loss(pos_weight)
optimizer = get_optimizer(model)

# -------- TRAIN --------
train(model, train_loader, loss_fn, optimizer, epochs=5)

# -------- EVALUATE ON UNSEEN TEST DATA --------
metrics = evaluate(model, test_loader)

print("\n📊 CENTRALIZED MODEL TEST RESULTS")
print(f"Accuracy : {metrics['accuracy']:.4f}")
print(f"Precision: {metrics['precision']:.4f}")
print(f"Recall   : {metrics['recall']:.4f}")
print(f"F1 Score : {metrics['f1']:.4f}")