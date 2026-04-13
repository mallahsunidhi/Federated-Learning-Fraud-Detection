import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd

class FraudDataset(Dataset):
    def __init__(self, file_path):
        df = pd.read_csv(file_path)

        # 🔥 REMOVE unwanted columns safely
        drop_cols = ["Time", "Unnamed: 0"]

        for col in drop_cols:
            if col in df.columns:
                df = df.drop(columns=[col])

        # Separate features and label
        self.X = df.drop(columns=['Class']).values
        self.y = df['Class'].values

        # Convert to tensor
        self.X = torch.tensor(self.X, dtype=torch.float32)
        self.y = torch.tensor(self.y, dtype=torch.float32).view(-1, 1)

        # 🔥 DEBUG (TEMPORARY)
        print(f"Loaded {file_path}, Shape: {self.X.shape}")

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def get_dataloader(file_path, batch_size=32):
    dataset = FraudDataset(file_path)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)