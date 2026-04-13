import flwr as fl
import torch
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.train_utils import get_loss, get_optimizer
from utils.train import train
from utils.evaluate import evaluate


class FraudClient(fl.client.NumPyClient):
    def __init__(self, model, train_loader, mu=0.0):
        self.model = model
        self.train_loader = train_loader
        self.mu = mu

    def get_parameters(self, config):
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters):
        state_dict = dict(zip(self.model.state_dict().keys(), parameters))
        self.model.load_state_dict(
            {k: torch.tensor(v, dtype=torch.float32) for k, v in state_dict.items()},
            strict=True
        )

    def fit(self, parameters, config):
        self.set_parameters(parameters)

        # Save global model params before local update
        global_params = [param.detach().clone() for param in self.model.parameters()]

        # Collect labels
        all_labels = []
        for _, y in self.train_loader:
            all_labels.append(y)

        y_train = torch.cat(all_labels)

        # Class imbalance
        normal_count = (y_train == 0).sum()
        fraud_count = (y_train == 1).sum()

        if fraud_count == 0:
            fraud_count = torch.tensor(1)

        pos_weight = (normal_count / fraud_count) * 0.3
        loss_fn = get_loss(pos_weight)
        optimizer = get_optimizer(self.model)

        # Train
        train(
            self.model,
            self.train_loader,
            loss_fn,
            optimizer,
            epochs=5,
            global_params=global_params,
            mu=self.mu
        )

        return self.get_parameters(config), len(self.train_loader.dataset), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        metrics = evaluate(self.model, self.train_loader, threshold=0.9)
        return float(0.0), len(self.train_loader.dataset), metrics