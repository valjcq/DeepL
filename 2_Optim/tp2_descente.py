from multiprocessing import context
import torch
import datetime
from torch.utils.tensorboard import SummaryWriter
from tp1_core import MSE, Linear, Context


# Les données supervisées
x = torch.randn(50, 13)
y = torch.randn(50, 3)

# Les paramètres du modèle à optimiser
w = torch.nn.Parameter(torch.randn(13, 3))
b = torch.nn.Parameter(torch.randn(3))
# b.requires_grad = True
# w.requires_grad = True

epsilon = 0.05
# writer = SummaryWriter(log_dir="2_Optim/runs_SGD/runs"+datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
writer = SummaryWriter(log_dir="2_Optim/runs_Adam/runs"+datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
context_linear = Context()
context_loss = Context()
linear = Linear()
optim = torch.optim.Adam([w, b], lr=epsilon)
# Boucle d'optimisation
for n_iter in range(100):
    y_pred = linear.forward(context_linear, x, w, b)
    loss = MSE.forward(context_loss, y_pred, y)
    # `loss` doit correspondre au coût MSE calculé à cette itération
    # on peut visualiser avec
    # tensorboard --logdir runs/
    writer.add_scalar('Loss/train', loss, n_iter)

    writer.flush()
    # Affichage de la loss
    # Sortie directe
    print(f"Itérations {n_iter}: loss {loss}")

    optim.zero_grad()
    loss.backward()
    optim.step()

writer.close()

# The optimizations seems faster with Adam than with SGD