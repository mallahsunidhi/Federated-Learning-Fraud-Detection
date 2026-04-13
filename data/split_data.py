import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load raw dataset
df = pd.read_csv("data/creditcard.csv")

# Split first
train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    stratify=df["Class"],
    random_state=42
)

# Fit scaler only on train
scaler = StandardScaler()
train_df["Amount"] = scaler.fit_transform(train_df[["Amount"]])
test_df["Amount"] = scaler.transform(test_df[["Amount"]])

# Save
train_df.to_csv("data/train_data.csv", index=False)
test_df.to_csv("data/test_data.csv", index=False)

print("Train/Test split with Amount normalization done")