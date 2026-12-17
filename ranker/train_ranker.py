import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib


# ============================================================
# PATHS
# ============================================================

BASE_DIR = r"D:\Sem-3\youtube_recommendation"

DATA_FILE = os.path.join(
    BASE_DIR,
    "ranker",
    "ranker_training_data.csv"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "ranker",
    "models"
)

os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_FILE = os.path.join(
    MODEL_DIR,
    "dnn_ranker.pt"
)

SCALER_FILE = os.path.join(
    MODEL_DIR,
    "ranker_scaler.joblib"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 70)
print("STEP 7.2 - TRAINING DNN RANKER")
print("=" * 70)

print("\nDevice :", device)


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(DATA_FILE)

print("\nDataset shape :", df.shape)


# ============================================================
# FEATURES
# ============================================================

feature_columns = [
    "Views",
    "Likes",
    "Comments",
    "Like_Rate",
    "Comment_Rate",
    "Engagement_Rate",
    "Log_Views",
    "Log_Likes",
    "Log_Comments",
    "Video_Age_Days",
    "View_Growth",
    "Like_Growth",
    "Comment_Growth",
    "View_Velocity",
    "Like_Velocity",
    "Comment_Velocity",
    "Historical_Engagement_Rate",
    "Trend_Score",
    "History_Days",
    "Snapshot_Count",
    "Views_Score",
    "Likes_Score",
    "Comments_Score",
    "Engagement_Score",
    "Trend_Score_Normalized",
    "Freshness_Score"
]

target_column = "Ranking_Target"


X = df[feature_columns].values.astype(
    np.float32
)

y = df[target_column].values.astype(
    np.float32
)


# ============================================================
# TRAIN / VALIDATION / TEST SPLIT
# ============================================================

indices = np.arange(len(df))

train_idx, temp_idx = train_test_split(
    indices,
    test_size=0.30,
    random_state=SEED
)

val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=0.50,
    random_state=SEED
)


X_train = X[train_idx]
y_train = y[train_idx]

X_val = X[val_idx]
y_val = y[val_idx]

X_test = X[test_idx]
y_test = y[test_idx]


print("\nData split:")
print("Train      :", len(X_train))
print("Validation :", len(X_val))
print("Test       :", len(X_test))


# ============================================================
# STANDARDIZATION
# ============================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(
    X_train
)

X_val = scaler.transform(
    X_val
)

X_test = scaler.transform(
    X_test
)


joblib.dump(
    scaler,
    SCALER_FILE
)


# ============================================================
# CONVERT TO TORCH
# ============================================================

X_train = torch.tensor(
    X_train,
    dtype=torch.float32
)

y_train = torch.tensor(
    y_train.reshape(-1, 1),
    dtype=torch.float32
)

X_val = torch.tensor(
    X_val,
    dtype=torch.float32
)

y_val = torch.tensor(
    y_val.reshape(-1, 1),
    dtype=torch.float32
)

X_test = torch.tensor(
    X_test,
    dtype=torch.float32
)

y_test = torch.tensor(
    y_test.reshape(-1, 1),
    dtype=torch.float32
)


X_train = X_train.to(device)
y_train = y_train.to(device)

X_val = X_val.to(device)
y_val = y_val.to(device)

X_test = X_test.to(device)
y_test = y_test.to(device)


# ============================================================
# DNN MODEL
# ============================================================

class DNNRanker(nn.Module):

    def __init__(self, input_size):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_size, 64),

            nn.ReLU(),

            nn.Dropout(0.20),

            nn.Linear(64, 32),

            nn.ReLU(),

            nn.Dropout(0.10),

            nn.Linear(32, 16),

            nn.ReLU(),

            nn.Linear(16, 1),

            nn.Sigmoid()
        )


    def forward(self, x):

        return self.network(x)


model = DNNRanker(
    input_size=len(feature_columns)
).to(device)


print("\nModel:")
print(model)


# ============================================================
# LOSS + OPTIMIZER
# ============================================================

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=1e-5
)


# ============================================================
# TRAINING
# ============================================================

epochs = 300

best_val_loss = float("inf")

patience = 30
patience_counter = 0

print("\n" + "=" * 70)
print("TRAINING")
print("=" * 70)


for epoch in range(1, epochs + 1):

    # -------------------------
    # TRAIN
    # -------------------------

    model.train()

    optimizer.zero_grad()

    train_output = model(
        X_train
    )

    train_loss = criterion(
        train_output,
        y_train
    )

    train_loss.backward()

    optimizer.step()


    # -------------------------
    # VALIDATION
    # -------------------------

    model.eval()

    with torch.no_grad():

        val_output = model(
            X_val
        )

        val_loss = criterion(
            val_output,
            y_val
        )


    # -------------------------
    # EARLY STOPPING
    # -------------------------

    if val_loss.item() < best_val_loss:

        best_val_loss = val_loss.item()

        patience_counter = 0

        torch.save(
            model.state_dict(),
            MODEL_FILE
        )

    else:

        patience_counter += 1


    # -------------------------
    # PRINT
    # -------------------------

    if (
        epoch == 1
        or epoch % 10 == 0
    ):

        print(
            f"Epoch {epoch:03d} | "
            f"Train Loss: {train_loss.item():.6f} | "
            f"Val Loss: {val_loss.item():.6f}"
        )


    if patience_counter >= patience:

        print(
            f"\nEarly stopping at epoch {epoch}"
        )

        break


# ============================================================
# LOAD BEST MODEL
# ============================================================

model.load_state_dict(
    torch.load(
        MODEL_FILE,
        map_location=device
    )
)

model.eval()


# ============================================================
# TEST
# ============================================================

with torch.no_grad():

    predictions = model(
        X_test
    ).cpu().numpy().flatten()


actual = y_test.cpu().numpy().flatten()


mae = mean_absolute_error(
    actual,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(
        actual,
        predictions
    )
)

r2 = r2_score(
    actual,
    predictions
)


# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 70)
print("DNN RANKER RESULTS")
print("=" * 70)

print(
    f"\nMAE  : {mae:.6f}"
)

print(
    f"RMSE : {rmse:.6f}"
)

print(
    f"R²   : {r2:.6f}"
)


# ============================================================
# SAVE MODEL INFORMATION
# ============================================================

input_dimension_file = os.path.join(
    MODEL_DIR,
    "input_dimension.txt"
)

with open(
    input_dimension_file,
    "w"
) as f:

    f.write(
        str(len(feature_columns))
    )


print("\n" + "=" * 70)
print("MODEL SAVED")
print("=" * 70)

print(
    "\nModel  :",
    MODEL_FILE
)

print(
    "Scaler :",
    SCALER_FILE
)

print(
    "Input features :",
    len(feature_columns)
)

print("\n" + "=" * 70)