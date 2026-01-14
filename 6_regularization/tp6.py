import logging
logging.basicConfig(level=logging.INFO)

import os
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import click


from sklearn.datasets import fetch_openml

# Changer le DATA_PATH
DATA_PATH = "tmp/mnist_data/"


# Ratio du jeu de train à utiliser
TRAIN_RATIO = 0.05
TEST_RATIO = 0.2


def store_grad(var):
    """Stores the gradient during backward

    For a tensor x, call `store_grad(x)`
    before `loss.backward`. The gradient will be available
    as `x.grad`

    """
    def hook(grad):
        var.grad = grad
    var.register_hook(hook)
    return var


class MNISTDataset(Dataset):
    def __init__(self, data_path=DATA_PATH):
        self.data_path = data_path

        # Charger les données depuis OpenML
        mnist = fetch_openml('mnist_784',
                             version=1,
                             data_home=self.data_path,
                             as_frame=False)
        self.X = mnist['data'].astype('float32') / 255.0
        self.y = mnist['target'].astype('int64')

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return torch.tensor(self.X[idx]), torch.tensor(self.y[idx])


full_dataset = MNISTDataset(data_path=DATA_PATH)
len_full = len(full_dataset)
dataset_train, dataset_test = random_split(
    full_dataset,
    [int(len_full*TRAIN_RATIO), len_full - int(len_full*TRAIN_RATIO)])
dataloader_train = DataLoader(dataset_train, batch_size=300, shuffle=True)
dataloader_test = DataLoader(dataset_test, batch_size=300, shuffle=False)
logging.info(f"Train dataset size: {len(dataset_train)}")
logging.info(f"Test dataset size: {len(dataset_test)}")

size_linear = 100
INPUT_DIM = 28*28
NUM_CLASSES = 10


class Model(nn.Module):
    def __init__(self, input_dim,
                 num_classes, dims, dropouts, normalization="identity"):
        super(Model, self).__init__()
        layers = []
        prev_dim = input_dim
        for ix, dim in enumerate(dims):
            layers.append(nn.Linear(prev_dim, dim))
            if normalization == "batchnorm":
                layers.append(nn.BatchNorm1d(dim))
            elif normalization == "layernorm":
                layers.append(nn.LayerNorm(dim))
            elif normalization == "identity":
                pass
            else:
                raise ValueError(f"Unknown normalization: {normalization}")
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropouts[ix]))
            prev_dim = dim
        layers.append(nn.Linear(prev_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        self.saved_inputs = []  # reset

        for layer in self.net:
            if not isinstance(layer, nn.Linear):
                x = layer(x)
                continue
            x = x.clone().detach().requires_grad_(True)
            store_grad(x)                        # store gradient
            self.saved_inputs.append(x)          # save activation
            x = layer(x)                         # forward through Linear

        return x


EPOCHS = 100

normalizations = ["identity", "batchnorm", "layernorm"]  # whatever you want

for norm in normalizations:
    l_entropy = []
    print(f"\n=== Running experiment with normalization = {norm} ===")

    # Create TensorBoard writer for this experiment
    writer = SummaryWriter(log_dir=f"runs/mnist_norm_{norm}/")

    # Recreate model, optimizer, dataloaders if necessary
    model = Model(INPUT_DIM,
                  NUM_CLASSES,
                  [size_linear, size_linear] * 3,
                  [0.2, 0.2] * 3,
                  normalization=norm)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    pbar = tqdm(range(EPOCHS), desc=f"{norm}")

    for epoch in pbar:
        model.train()
        for xb, yb in dataloader_train:
            xb = xb.view(xb.size(0), -1)
            logits = model(xb)
            loss_value = loss_fn(logits, yb)

            optimizer.zero_grad()
            loss_value.backward()  # gradient are stored by hooks
            optimizer.step()

            writer.add_scalar("train/loss", loss_value.item(), epoch)

        # --- evaluation ---
        model.eval()
        total_correct = 0
        total_count = 0
        # Disable gradient computation for evaluation
        with torch.no_grad():
            for xb, yb in dataloader_test:
                xb = xb.view(xb.size(0), -1)
                logits = model(xb)
                preds = logits.argmax(dim=1)

                total_correct += (preds == yb).sum().item()
                total_count += yb.size(0)

                writer.add_scalar("test/loss",
                                  loss_fn(logits, yb).item(),
                                  epoch)
                # entropy log
                probs = F.softmax(logits, dim=1)
                log_probs = F.log_softmax(logits, dim=1)
                entropy = - (probs * log_probs).sum(dim=1).mean().item()
                l_entropy.append(entropy)
                writer.add_scalar("test/entropy", entropy, epoch)
        accuracy = total_correct / total_count
        writer.add_scalar("test/accuracy", accuracy, epoch)
        pbar.set_postfix({"accuracy": accuracy})

        #  Log histograms every 20 epochs
        if epoch % 20 == 0:
            # weights histograms
            weight_linear = [
                model.net[i].weight for i in range(
                    len(model.net)) if isinstance(model.net[i], nn.Linear)]
            for ix, w in enumerate(weight_linear):
                writer.add_histogram(
                    f"weights/layer_{ix}_weights", w, epoch)
            # entropy histogram
            writer.add_histogram("test/entropy_hist",
                                 torch.tensor(l_entropy), epoch)
            # inputs gradients histograms
            for ix, inp in enumerate(model.saved_inputs):
                if inp.grad is not None:
                    writer.add_histogram(
                        f"grads/layer_{ix}_input_grads", inp.grad, epoch)
    # add entropy histogram at the end of training
    writer.add_histogram("test/entropy_hist", torch.tensor(l_entropy), epoch)

    writer.close()

print("All experiments done.")
