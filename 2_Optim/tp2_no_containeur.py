import torch
import torch.nn as nn

linear1 = nn.Linear(24, 100)
tanh1 = nn.Tanh()
linear2 = nn.Linear(100, 10)
mse_loss = nn.MSELoss()
x = torch.randn(10, 24)
y = torch.randn(10, 10)

n_epochs = 100
optimizer = torch.optim.SGD(list(linear1.parameters()) + list(linear2.parameters()), lr=0.1)
for n in range(0, n_epochs):
    # Forward
    h = linear1(x)
    h_tanh = tanh1(h)
    y_pred = linear2(h_tanh)

    loss = mse_loss(y_pred, y)

    print(f"Epoch {n} - loss: {loss.item()}")

    # Backward
    loss.backward()

    # Update weights
    optimizer.step()
    optimizer.zero_grad()
