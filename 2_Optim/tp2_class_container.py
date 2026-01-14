import torch
import torch.nn as nn

class Containeur(nn.Module):
    def __init__(self):
        super(Containeur, self).__init__()
        self.linear1 = nn.Linear(24, 100)
        self.tanh1 = nn.Tanh()
        self.linear2 = nn.Linear(100, 10)
        self.loss = nn.MSELoss()

    def forward(self, x):
        h = self.linear1(x)
        h_tanh = self.tanh1(h)
        y_pred = self.linear2(h_tanh)
        return y_pred


neural_network = Containeur()
mse_loss = nn.MSELoss()
x = torch.randn(10, 24)
y = torch.randn(10, 10)
n_epochs = 100
optimizer = torch.optim.SGD(neural_network.parameters(), lr=0.1)

for n in range(0, n_epochs):
    # Forward
    y_pred = neural_network(x)

    loss = neural_network.loss(y_pred, y)

    print(f"Epoch {n} - loss: {loss.item()}")

    # Backward
    loss.backward()

    # Update weights
    optimizer.step()
    optimizer.zero_grad()
