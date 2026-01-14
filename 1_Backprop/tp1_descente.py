from multiprocessing import context
import torch
from torch.utils.tensorboard import SummaryWriter
from tp1 import MSE, Linear, Context


# Les données supervisées
x = torch.randn(50, 13)
y = torch.randn(50, 3)

# Les paramètres du modèle à optimiser
w = torch.randn(13, 3)
b = torch.randn(3)

epsilon = 0.05
writer = SummaryWriter()

context_linear = Context()
context_loss = Context()
linear = Linear()
for n_iter in range(100):
    print(f"--- Itération {n_iter} ---")
    #  TODO:  Calcul du forward (loss)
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

    #  TODO:  Calcul du backward (grad_w, grad_b)
    grad_yhat, grad_y = MSE.backward(context_loss, grad_output=1)
    grad_x, grad_w, grad_b = linear.backward(context_linear, grad_output=grad_yhat)
    #  TODO:  Mise à jour des paramètres du modèle
    print(f'size w: {w.size()}')
    print(f'size grad_w: {grad_w.size()}')
    w -= epsilon * grad_w
    b -= epsilon * grad_b

writer.close()