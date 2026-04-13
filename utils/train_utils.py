import torch
import torch.nn as nn
import torch.optim as optim

def get_loss(pos_weight):
    return torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

def get_optimizer(model):
    return torch.optim.Adam(model.parameters(), lr=0.0005)