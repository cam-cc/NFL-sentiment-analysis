#just a deep version of the simple regressor
import numpy as np
import torch
from torch import nn

EPOCHS = 10
N_FEATURES = 2
N_OUTPUTS = 2


class DeepLinear(nn.Module):
    def __init__(self, n_features=N_FEATURES, n_outputs=N_OUTPUTS, hidden=None):
        super().__init__()
        hidden = hidden or n_features
        self.criterion = nn.MSELoss()
        self.model = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, n_outputs),
        )

    def forward(self, x):
        return self.model(x)

    def fit(self, X, y, epochs=EPOCHS, lr=1e-3, batch_size=32, verbose=True):
        """Train on X (n, n_features) and y (n, n_outputs). Returns per-epoch losses."""
        X = torch.as_tensor(np.asarray(X), dtype=torch.float32)
        y = torch.as_tensor(np.asarray(y), dtype=torch.float32)
        if y.ndim == 1:
            y = y.unsqueeze(1)

        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(X, y), batch_size=batch_size, shuffle=True
        )
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)

        self.train()  # nn.Module.train(): enable training mode
        history = []
        for epoch in range(1, epochs + 1):
            total = 0.0
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = self.criterion(self(xb), yb)
                loss.backward()
                optimizer.step()
                total += loss.item() * len(xb)
            epoch_loss = total / len(X)
            history.append(epoch_loss)
            if verbose:
                print(f"Epoch {epoch}/{epochs} - loss: {epoch_loss:.4f}")
        return history

    @torch.no_grad()
    def predict(self, X):
        self.eval()
        X = torch.as_tensor(np.asarray(X), dtype=torch.float32)
        return self(X).numpy()