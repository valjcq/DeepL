from pathlib import Path
import os
import torch
from torchvision.utils import make_grid
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import datetime

from tp2_dataset import MNISTDataset
# Téléchargement des données

train_dataset = MNISTDataset()
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# Tensorboard : rappel, lancer dans une console tensorboard --logdir runs
writer = SummaryWriter("2_Optim/autoencoder_runs/"+datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))


class Autoencoder(nn.Module):
    def __init__(self):
        super(Autoencoder, self).__init__()
        # Encoder weights
        self.enc_linear1 = nn.Linear(28**2, 28)
    
    def encode(self, x):
        x = F.relu(self.enc_linear1(x))
        return x

    def decode(self, x):
        # Use the transposed weights of encoder layers for decoding
        x = F.linear(x, self.enc_linear1.weight.T, bias=None)
        x = torch.sigmoid(x)  # To ensure output is between 0 and 1
        return x

    def forward(self, x):
        encoded = self.encode(x)
        decoded = self.decode(encoded)
        return decoded
    

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
model = Autoencoder().to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

num_epochs = 20
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for images, _ in train_loader:
        images = images.view(images.size(0), -1).to(device)  # On aplatit pour avoir un vecteur 784
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, images)

        # Backward pass and optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0) # On multiplie par la taille du batch pour avoir le loss de toutes les images

    epoch_loss = running_loss / len(train_loader.dataset)
    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}')
    writer.add_scalar('Loss/train', epoch_loss, epoch)


    # On enregistre une seule image reconstruite tous les 5 epochs
    if epoch % 5 == 0:
        model.eval()
        with torch.no_grad():
            sample_images, _ = next(iter(train_loader))

            # 8 images, reshape en (B, C, H, W)
            imgs = sample_images[:8].view(-1, 1, 28, 28).to(device)  # (8,1,28,28)

            # Reconstructions
            recon = model(imgs.view(imgs.size(0), -1)).view(-1, 1, 28, 28).cpu()

            # Assure que imgs est sur CPU et en format identique à recon
            imgs = imgs.cpu()

            # Concatène Original + Reconstruit → (16, 1, 28, 28)
            comparison = torch.cat([imgs, recon], dim=0)

            # Grille 2 lignes, 8 colonnes
            grid = make_grid(comparison, nrow=8, padding=2, normalize=True)

            writer.add_image("Comparaison Original vs Reconstruit", grid, epoch)
