import flwr as fl
import torch
from model.model import FraudModel

# -------- SAVE MODEL FUNCTION --------
def save_model(weights):
    model = FraudModel(input_dim=29)

    state_dict = dict(zip(model.state_dict().keys(), weights))
    model.load_state_dict({k: torch.tensor(v) for k, v in state_dict.items()})

    torch.save(model.state_dict(), "global_model.pth")
    print("✅ Global model saved!")


# -------- CUSTOM STRATEGY --------
class SaveModelStrategy(fl.server.strategy.FedAvg):
    def aggregate_fit(self, server_round, results, failures):
        aggregated_weights = super().aggregate_fit(server_round, results, failures)

        # aggregated_weights = (parameters, metrics)
        if aggregated_weights is not None:
            parameters, _ = aggregated_weights

            # Save only in last round
            if server_round == 5:
                weights = fl.common.parameters_to_ndarrays(parameters)
                save_model(weights)

        return aggregated_weights


# -------- METRICS AGGREGATION --------
def aggregate_metrics(metrics):
    total_examples = 0
    agg = {"accuracy": 0, "precision": 0, "recall": 0, "f1": 0}

    for num_examples, m in metrics:
        total_examples += num_examples
        for key in agg:
            if key in m:
                agg[key] += num_examples * m[key]

    for key in agg:
        agg[key] /= total_examples

    return agg


# -------- STRATEGY --------
strategy = SaveModelStrategy(
    min_fit_clients=5,
    min_evaluate_clients=5,
    min_available_clients=5,
    evaluate_metrics_aggregation_fn=aggregate_metrics,
)

# -------- START SERVER --------
fl.server.start_server(
    server_address="localhost:8080",
    config=fl.server.ServerConfig(num_rounds=5),
    strategy=strategy,
)