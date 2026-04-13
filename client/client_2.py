import flwr as fl
from client.client import FraudClient
from model.model import FraudModel
from utils.data_loader import get_dataloader

train_loader = get_dataloader("data/client_2.csv")
model = FraudModel(input_dim=29)

fl.client.start_numpy_client(
    server_address="localhost:8080",
    client=FraudClient(model, train_loader, mu=0.01),
)