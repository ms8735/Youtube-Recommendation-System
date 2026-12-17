import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = (
    BASE_DIR / "data" / "processed" / "videos_clean.csv"
)

EMBEDDINGS_FILE = (
    BASE_DIR / "embeddings" / "video_embeddings.npy"
)

TRAIN_FILE = (
    BASE_DIR / "dnn" / "train_pairs.npy"
)

VAL_FILE = (
    BASE_DIR / "dnn" / "val_pairs.npy"
)

TEST_FILE = (
    BASE_DIR / "dnn" / "test_pairs.npy"
)

MODEL_DIR = (
    BASE_DIR / "dnn" / "models"
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("=" * 70)
print("STEP 4 - DNN RECOMMENDATION RANKER TRAINING")
print("=" * 70)

print(f"\nDevice : {device}")


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(DATA_FILE)

embeddings = np.load(
    EMBEDDINGS_FILE
).astype(np.float32)

train_pairs = np.load(
    TRAIN_FILE
)

val_pairs = np.load(
    VAL_FILE
)

test_pairs = np.load(
    TEST_FILE
)


print("\nData loaded:")

print(f"Videos       : {len(df)}")
print(f"Embeddings   : {embeddings.shape}")

print(
    f"Train pairs  : {len(train_pairs)}"
)

print(
    f"Val pairs    : {len(val_pairs)}"
)

print(
    f"Test pairs   : {len(test_pairs)}"
)


# ============================================================
# NUMERIC FEATURES
# ============================================================

numeric_columns = [
    "Like_Rate",
    "Comment_Rate",
    "Engagement_Rate",
    "Log_Views",
    "Log_Likes",
    "Log_Comments",
    "Video_Age_Days"
]


numeric_features = (
    df[numeric_columns]
    .fillna(0)
    .astype(np.float32)
    .values
)


# ============================================================
# IMPORTANT:
# FIT SCALER ONLY ON TRAINING VIDEOS
# ============================================================

train_video_indices = np.unique(
    train_pairs[:, :2]
)

scaler = StandardScaler()

scaler.fit(
    numeric_features[
        train_video_indices
    ]
)

numeric_features_scaled = (
    scaler.transform(
        numeric_features
    ).astype(np.float32)
)


joblib.dump(
    scaler,
    MODEL_DIR / "numeric_scaler.joblib"
)


print("\nNumeric features:")
print(
    f"Features : {len(numeric_columns)}"
)

print(
    "Scaler fitted using training videos only."
)


# ============================================================
# FEATURE CREATION
# ============================================================

def create_pair_features(pairs):

    features = []
    labels = []

    for pair in pairs:

        idx_a = int(pair[0])
        idx_b = int(pair[1])
        label = int(pair[2])

        # ----------------------------------------------------
        # EMBEDDINGS
        # ----------------------------------------------------

        emb_a = embeddings[idx_a]

        emb_b = embeddings[idx_b]

        # ----------------------------------------------------
        # EMBEDDING RELATIONSHIP
        # ----------------------------------------------------

        absolute_difference = (
            np.abs(
                emb_a - emb_b
            )
        )

        embedding_product = (
            emb_a * emb_b
        )

        # ----------------------------------------------------
        # NUMERIC FEATURES
        # ----------------------------------------------------

        numeric_a = (
            numeric_features_scaled[
                idx_a
            ]
        )

        numeric_b = (
            numeric_features_scaled[
                idx_b
            ]
        )

        numeric_difference = (
            np.abs(
                numeric_a - numeric_b
            )
        )

        # ----------------------------------------------------
        # FINAL FEATURE VECTOR
        # ----------------------------------------------------

        feature_vector = np.concatenate(
            [
                emb_a,
                emb_b,
                absolute_difference,
                embedding_product,
                numeric_a,
                numeric_b,
                numeric_difference
            ]
        )

        features.append(
            feature_vector
        )

        labels.append(
            label
        )

    return (
        np.asarray(
            features,
            dtype=np.float32
        ),
        np.asarray(
            labels,
            dtype=np.float32
        )
    )


# ============================================================
# CREATE TRAINING FEATURES
# ============================================================

print("\nCreating training features...")

X_train, y_train = create_pair_features(
    train_pairs
)

X_val, y_val = create_pair_features(
    val_pairs
)

X_test, y_test = create_pair_features(
    test_pairs
)


print(
    f"Training feature shape   : {X_train.shape}"
)

print(
    f"Validation feature shape : {X_val.shape}"
)

print(
    f"Testing feature shape    : {X_test.shape}"
)


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print("\nClass distribution:")

print(
    f"Train positive : {int(y_train.sum())}"
)

print(
    f"Train negative : {int(len(y_train) - y_train.sum())}"
)

print(
    f"Val positive   : {int(y_val.sum())}"
)

print(
    f"Val negative   : {int(len(y_val) - y_val.sum())}"
)

print(
    f"Test positive  : {int(y_test.sum())}"
)

print(
    f"Test negative  : {int(len(y_test) - y_test.sum())}"
)


# ============================================================
# TORCH DATA
# ============================================================

X_train_tensor = torch.tensor(
    X_train,
    dtype=torch.float32
)

y_train_tensor = torch.tensor(
    y_train,
    dtype=torch.float32
)

X_val_tensor = torch.tensor(
    X_val,
    dtype=torch.float32
)

y_val_tensor = torch.tensor(
    y_val,
    dtype=torch.float32
)

X_test_tensor = torch.tensor(
    X_test,
    dtype=torch.float32
)

y_test_tensor = torch.tensor(
    y_test,
    dtype=torch.float32
)


train_dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor
)

val_dataset = TensorDataset(
    X_val_tensor,
    y_val_tensor
)

test_dataset = TensorDataset(
    X_test_tensor,
    y_test_tensor
)


train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=64,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)


# ============================================================
# DNN MODEL
# ============================================================

class RecommendationDNN(nn.Module):

    def __init__(
        self,
        input_dim
    ):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(
                input_dim,
                512
            ),

            nn.ReLU(),

            nn.BatchNorm1d(
                512
            ),

            nn.Dropout(
                0.30
            ),

            nn.Linear(
                512,
                256
            ),

            nn.ReLU(),

            nn.BatchNorm1d(
                256
            ),

            nn.Dropout(
                0.25
            ),

            nn.Linear(
                256,
                64
            ),

            nn.ReLU(),

            nn.Dropout(
                0.15
            ),

            nn.Linear(
                64,
                1
            )
        )


    def forward(self, x):

        return self.network(x).squeeze(1)


# ============================================================
# MODEL
# ============================================================

input_dim = X_train.shape[1]

model = RecommendationDNN(
    input_dim
).to(device)


print("\nModel:")
print(
    f"Input dimension : {input_dim}"
)


# ============================================================
# CLASS WEIGHT
# ============================================================

positive_count = y_train.sum()

negative_count = (
    len(y_train)
    - positive_count
)

pos_weight_value = (
    negative_count
    / positive_count
)


pos_weight = torch.tensor(
    [pos_weight_value],
    dtype=torch.float32,
    device=device
)


print(
    f"\nPositive class weight : "
    f"{pos_weight_value:.4f}"
)


# ============================================================
# LOSS
# ============================================================

criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.001,
    weight_decay=1e-4
)


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate(
    model,
    loader
):

    model.eval()

    all_labels = []
    all_predictions = []
    all_probabilities = []

    total_loss = 0.0

    with torch.no_grad():

        for X_batch, y_batch in loader:

            X_batch = X_batch.to(device)

            y_batch = y_batch.to(device)

            logits = model(
                X_batch
            )

            loss = criterion(
                logits,
                y_batch
            )

            total_loss += (
                loss.item()
                * len(y_batch)
            )

            probabilities = torch.sigmoid(
                logits
            )

            predictions = (
                probabilities >= 0.5
            ).float()

            all_labels.extend(
                y_batch.cpu().numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )


    labels = np.asarray(
        all_labels
    )

    predictions = np.asarray(
        all_predictions
    )

    probabilities = np.asarray(
        all_probabilities
    )


    accuracy = accuracy_score(
        labels,
        predictions
    )

    precision = precision_score(
        labels,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        labels,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        labels,
        predictions,
        zero_division=0
    )

    try:

        auc = roc_auc_score(
            labels,
            probabilities
        )

    except ValueError:

        auc = 0.0


    average_loss = (
        total_loss
        / len(loader.dataset)
    )


    return (
        average_loss,
        accuracy,
        precision,
        recall,
        f1,
        auc
    )


# ============================================================
# TRAINING
# ============================================================

EPOCHS = 30

PATIENCE = 5

best_val_loss = float(
    "inf"
)

patience_counter = 0


print("\n" + "=" * 70)
print("STARTING TRAINING")
print("=" * 70)


for epoch in range(
    1,
    EPOCHS + 1
):

    model.train()

    running_loss = 0.0


    for X_batch, y_batch in train_loader:

        X_batch = X_batch.to(device)

        y_batch = y_batch.to(device)


        optimizer.zero_grad()


        logits = model(
            X_batch
        )


        loss = criterion(
            logits,
            y_batch
        )


        loss.backward()

        optimizer.step()


        running_loss += (
            loss.item()
            * len(y_batch)
        )


    train_loss = (
        running_loss
        / len(train_loader.dataset)
    )


    (
        val_loss,
        val_accuracy,
        val_precision,
        val_recall,
        val_f1,
        val_auc
    ) = evaluate(
        model,
        val_loader
    )


    print(
        f"\nEpoch {epoch:02d}/{EPOCHS}"
    )

    print(
        f"Train Loss : {train_loss:.4f}"
    )

    print(
        f"Val Loss   : {val_loss:.4f}"
    )

    print(
        f"Val Acc    : {val_accuracy:.4f}"
    )

    print(
        f"Val Prec   : {val_precision:.4f}"
    )

    print(
        f"Val Recall : {val_recall:.4f}"
    )

    print(
        f"Val F1     : {val_f1:.4f}"
    )

    print(
        f"Val AUC    : {val_auc:.4f}"
    )


    # ========================================================
    # EARLY STOPPING
    # ========================================================

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        patience_counter = 0

        torch.save(
            model.state_dict(),
            MODEL_DIR / "recommendation_dnn.pt"
        )

        print(
            "✓ Best model saved"
        )

    else:

        patience_counter += 1

        print(
            f"No improvement "
            f"({patience_counter}/{PATIENCE})"
        )

        if patience_counter >= PATIENCE:

            print(
                "\nEarly stopping."
            )

            break


# ============================================================
# LOAD BEST MODEL
# ============================================================

model.load_state_dict(
    torch.load(
        MODEL_DIR / "recommendation_dnn.pt",
        map_location=device
    )
)


# ============================================================
# FINAL TEST
# ============================================================

print("\n" + "=" * 70)
print("FINAL TEST PERFORMANCE")
print("=" * 70)


(
    test_loss,
    test_accuracy,
    test_precision,
    test_recall,
    test_f1,
    test_auc
) = evaluate(
    model,
    test_loader
)


print(
    f"\nTest Loss      : {test_loss:.4f}"
)

print(
    f"Test Accuracy  : {test_accuracy:.4f}"
)

print(
    f"Test Precision : {test_precision:.4f}"
)

print(
    f"Test Recall    : {test_recall:.4f}"
)

print(
    f"Test F1        : {test_f1:.4f}"
)

print(
    f"Test ROC-AUC    : {test_auc:.4f}"
)


# ============================================================
# SAVE INPUT DIMENSION
# ============================================================

np.save(
    MODEL_DIR / "input_dimension.npy",
    np.array(
        [input_dim]
    )
)


print("\n" + "=" * 70)
print("DNN TRAINING COMPLETE")
print("=" * 70)

print("\nSaved model:")
print(
    MODEL_DIR / "recommendation_dnn.pt"
)

print("\nSaved scaler:")
print(
    MODEL_DIR / "numeric_scaler.joblib"
)

print("\nSaved input dimension:")
print(
    MODEL_DIR / "input_dimension.npy"
)