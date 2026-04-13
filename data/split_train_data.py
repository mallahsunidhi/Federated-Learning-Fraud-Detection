import pandas as pd
import numpy as np

df = pd.read_csv("data/train_data.csv")
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

clients = np.array_split(df, 5)

for i, client_data in enumerate(clients):
    client_data.to_csv(f"data/client_{i+1}.csv", index=False)

print("Client files created")