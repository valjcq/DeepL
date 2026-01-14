import torch
import torch.nn as nn


linear1 = nn.Linear(24, 100)
tanh1 = nn.Tanh()
linear2 = nn.Linear(100, 10)
mse_loss = nn.MSELoss()
x = torch.randn(10, 24)
y = torch.randn(10, 10)

containeur = nn.Sequential(
    linear1,
    tanh1,
    linear2
)
n_epochs = 100
optimizer = torch.optim.SGD(containeur.parameters(), lr=0.1)
for n in range(0, n_epochs):
    # Forward
    y_pred = containeur(x)

    loss = mse_loss(y_pred, y)

    print(f"Epoch {n} - loss: {loss.item()}")

    # Backward
    loss.backward()

    # Update weights
    optimizer.step()
    optimizer.zero_grad()
