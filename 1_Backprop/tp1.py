
import torch
from torch.autograd import Function
from torch.autograd import gradcheck


class Context:
    """Un objet contexte très simplifié pour simuler PyTorch

    Un contexte différent doit être utilisé à chaque forward
    """
    def __init__(self):
        self._saved_tensors = ()

    def save_for_backward(self, *args):
        self._saved_tensors = args

    @property
    def saved_tensors(self):
        return self._saved_tensors


class MSE(Function):
    """Début d'implementation de la fonction MSE"""
    @staticmethod
    def forward(ctx, yhat, y):
        # Garde les valeurs nécessaires pour le backwards
        ctx.save_for_backward(yhat, y)

        # Calcul de la loss MSE
        loss = torch.mean((yhat - y) ** 2)
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        # Calcul du gradient du module par rapport a chaque groupe d'entrées
        yhat, y = ctx.saved_tensors

        grad_yhat = 2 * (yhat - y) / yhat.numel() * grad_output
        grad_y = -2 * (yhat - y) / yhat.numel() * grad_output
        return grad_yhat, grad_y


class Linear(Function):
    """Début d'implementation de la fonction Linear"""
    @staticmethod
    def forward(ctx, x, w, b):
        # Garde les valeurs nécessaires pour le backwards
        ctx.save_for_backward(x, w, b)

        # Calcul de la sortie du module Linear
        out = x.mm(w) + b
        return out

    @staticmethod
    def backward(ctx, grad_output):
        # Calcul du gradient du module par rapport a chaque groupe d'entrées
        x, w, b = ctx.saved_tensors

        grad_x = grad_output.mm(w.T)  # (N,D_out) x (D_out,D_in) -> (N,D_in) .mm does matrix multiplication
        grad_w = grad_output.T.mm(x).T  # (D_out,N) x (N,D_in) -> (D_out,D_in) .mm does matrix multiplication
        grad_b = grad_output.sum(0)  # sum over the batch dimension N
        return grad_x, grad_w, grad_b


# Utile dans ce TP que pour le script tp1_gradcheck
mse = MSE.apply
linear = Linear.apply
