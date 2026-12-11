"""Part B, Stage 3: the neural network that challenges the Stage 2 cancellation model.

The network receives the output of Stage 2's fitted preprocessing, so both models see exactly the
same features of every order.
"""
import copy

import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
HIDDEN_UNITS = (64, 32)  # the brief's two hidden layers
BATCH_SIZE = 256
LEARNING_RATE = 1e-3     # Adam's usual starting value
MAX_EPOCHS = 60          # the brief's cap
PATIENCE = 8             # early stopping: epochs in a row without a better validation PR-AUC
# Decision D12: reduce on plateau halves the learning rate once the validation PR-AUC has gone
# PLATEAU_PATIENCE + 1 = 4 epochs in a row without improving. That is fewer than early stopping's 8,
# so the rate can drop before training stops.
PLATEAU_FACTOR = 0.5
PLATEAU_PATIENCE = 3


class CancelMLP(nn.Module):
    """A multi-layer perceptron: n_features inputs, hidden layers of 64 and 32 units, one output.

    Each hidden layer is linear, then batch normalisation, then ReLU. The output layer is linear
    only. The output is a logit (the log-odds of a cancellation), not a probability: the sigmoid
    that turns one into the other is applied later, by the loss while training and by us when
    predicting.
    """

    def __init__(self, n_features: int):
        super().__init__()
        first, second = HIDDEN_UNITS
        self.layers = nn.Sequential(
            nn.Linear(n_features, first), nn.BatchNorm1d(first), nn.ReLU(),
            nn.Linear(first, second), nn.BatchNorm1d(second), nn.ReLU(),
            nn.Linear(second, 1),
        )
        # He (Kaiming) initialisation: random weights with a standard deviation of sqrt(2 / inputs),
        # which keeps the signal's size steady from layer to layer when the activation is ReLU.
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Orders in (rows x features), one logit per order out."""
        return self.layers(x).squeeze(1)


def make_model(n_features: int) -> CancelMLP:
    """A new, untrained network. The seed makes its random starting weights the same every time."""
    torch.manual_seed(SEED)
    return CancelMLP(n_features)


def parameter_formulas(n_features: int) -> pd.DataFrame:
    """Task 1: how many numbers the network learns, by formula, without looking inside the model.

    A linear layer has one weight per input-output pair, plus one bias per output. A
    batch-normalisation layer has one scale and one shift per unit.
    """
    first, second = HIDDEN_UNITS
    rows = []
    for inputs, outputs in [(n_features, first), (first, second), (second, 1)]:
        rows.append((f"Linear, {inputs} to {outputs}", f"{inputs} x {outputs} + {outputs}",
                     inputs * outputs + outputs))
        if outputs in HIDDEN_UNITS:  # the output layer has no batch normalisation
            rows.append((f"Batch normalisation, {outputs}", f"{outputs} + {outputs}", 2 * outputs))
    return pd.DataFrame(rows, columns=["Layer", "Formula", "Parameters"])


def make_loss(y_fit: torch.Tensor) -> nn.BCEWithLogitsLoss:
    """Task 2: binary cross-entropy on the logits, with the cancelled orders weighted up.

    pos_weight = completed orders per cancelled one in the fit part, so the loss counts each
    cancelled order that many times and both classes weigh the same in total. BCEWithLogitsLoss
    applies the sigmoid itself, in a form that stays accurate for very large or small logits.
    """
    pos_weight = (y_fit == 0).sum() / (y_fit == 1).sum()
    return nn.BCEWithLogitsLoss(pos_weight=pos_weight)


def make_loader(X: torch.Tensor, y: torch.Tensor) -> DataLoader:
    """Task 3: mini-batches of 256 orders, in a new random order every epoch (seeded)."""
    generator = torch.Generator().manual_seed(SEED)
    return DataLoader(TensorDataset(X, y), batch_size=BATCH_SIZE, shuffle=True, generator=generator)


def train_one_epoch(model: CancelMLP, loader: DataLoader, loss_fn: nn.Module,
                    optimizer: torch.optim.Optimizer) -> float:
    """Task 3: one pass over the fit part, one update per mini-batch. Returns the mean loss."""
    model.train()  # batch normalisation uses each batch's own mean and variance
    total = 0.0
    for X_batch, y_batch in loader:
        optimizer.zero_grad()            # 1. clear the gradients left by the previous batch
        logits = model(X_batch)          # 2. forward pass: a logit for every order in the batch
        loss = loss_fn(logits, y_batch)  # 3. loss: how wrong those logits are
        loss.backward()                  # 4. backward pass: the gradient of every parameter
        optimizer.step()                 # 5. optimiser step: Adam moves every parameter a little
        total += loss.item() * len(y_batch)
    return total / len(loader.dataset)


def predict_logits(model: CancelMLP, X: torch.Tensor) -> torch.Tensor:
    """Logits for every row of X, in evaluation mode and without gradient tracking."""
    model.eval()  # batch normalisation uses the running mean and variance kept during training
    with torch.no_grad():
        logits = model(X)
    assert not logits.requires_grad, "evaluation must not track gradients"
    return logits


def evaluate(model: CancelMLP, X: torch.Tensor, y: torch.Tensor, loss_fn: nn.Module) -> dict:
    """The loss and the PR-AUC (average precision) of the model on X, y."""
    logits = predict_logits(model, X)
    risk = torch.sigmoid(logits)  # logit to probability of cancellation
    return {"loss": loss_fn(logits, y).item(),
            "pr_auc": average_precision_score(y.numpy(), risk.numpy())}


def make_scheduler(kind: str | None, optimizer: torch.optim.Optimizer):
    """Task 4: "plateau" (decision D12), "cosine" (lowers the rate along a fixed curve to 0 at
    epoch 60) or None (the rate stays at LEARNING_RATE)."""
    if kind == "plateau":  # mode="max": for PR-AUC, higher is better
        return ReduceLROnPlateau(optimizer, mode="max", factor=PLATEAU_FACTOR, patience=PLATEAU_PATIENCE)
    if kind == "cosine":
        return CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)
    if kind is None:
        return None
    raise ValueError(f"unknown scheduler: {kind}")


def train_network(X_fit: torch.Tensor, y_fit: torch.Tensor, X_val: torch.Tensor, y_val: torch.Tensor,
                  scheduler_kind: str | None = "plateau",
                  patience: int | None = PATIENCE) -> tuple[CancelMLP, pd.DataFrame, int | None]:
    """Tasks 2 to 4: train a new network on the fit part, scoring the validation set every epoch.

    Early stopping: training stops once the validation PR-AUC has gone `patience` epochs in a row
    without beating its best (patience=None: never; all MAX_EPOCHS epochs run). Either way the
    network returned has the weights of its best epoch. Also returns one row per epoch and the
    epoch at which early stopping triggered (None if it did not).
    """
    model = make_model(X_fit.shape[1])
    loss_fn = make_loss(y_fit)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = make_scheduler(scheduler_kind, optimizer)
    loader = make_loader(X_fit, y_fit)

    best_score, best_state, waited, stopped_at, rows = -1.0, None, 0, None, []
    for epoch in range(1, MAX_EPOCHS + 1):
        rate = optimizer.param_groups[0]["lr"]  # the learning rate used in this epoch
        train_loss = train_one_epoch(model, loader, loss_fn, optimizer)
        val = evaluate(model, X_val, y_val, loss_fn)
        rows.append({"Epoch": epoch, "Training loss": train_loss, "Validation loss": val["loss"],
                     "Validation PR-AUC": val["pr_auc"], "Learning rate": rate})

        if val["pr_auc"] > best_score:
            # A copy, not the live weights, which the next epochs keep changing. The state dict also
            # holds the running mean and variance of batch normalisation.
            best_score, best_state, waited = val["pr_auc"], copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1

        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(val["pr_auc"])  # it decides from the score whether to lower the rate
        elif scheduler is not None:
            scheduler.step()               # cosine: the next point on its fixed curve

        if patience is not None and waited == patience:
            stopped_at = epoch
            break

    model.load_state_dict(best_state)
    return model, pd.DataFrame(rows), stopped_at
