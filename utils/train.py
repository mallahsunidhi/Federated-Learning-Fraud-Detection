import torch

def train(model, dataloader, loss_fn, optimizer, epochs=5, global_params=None, mu=0.0):
    model.train()

    for epoch in range(epochs):
        total_loss = 0.0

        for X, y in dataloader:
            optimizer.zero_grad()

            outputs = model(X)
            loss = loss_fn(outputs, y)

            # FedProx penalty
            if global_params is not None and mu > 0:
                prox_term = 0.0
                for param, global_param in zip(model.parameters(), global_params):
                    prox_term += torch.sum((param - global_param) ** 2)
                loss = loss + (mu / 2) * prox_term

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1}, Avg Loss: {avg_loss:.4f}")