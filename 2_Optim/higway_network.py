import torch
import time
import tensorboard
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
import torch.nn as nn

class HighwayNetwork(nn.Module):
    def __init__(self, input_size, num_layers=5):
        super(HighwayNetwork, self).__init__()
        self.num_layers = num_layers
        self.input_size = input_size
        
        self.transform_layers = nn.ModuleList([nn.Linear(input_size, input_size) for _ in range(num_layers)])
        self.gate_layers = nn.ModuleList([nn.Linear(input_size, input_size) for _ in range(num_layers)])

        for gate in self.gate_layers:
            gate.bias.data.fill_(-2.0)  # or -1, -3 depending on depth

    def forward(self, x):
        for i in range(self.num_layers):
            transform_gate = torch.sigmoid(self.gate_layers[i](x))
            transformed = torch.relu(self.transform_layers[i](x))
            x = transform_gate * transformed + (1 - transform_gate) * x
        return x

# Création d'un modèle linéaire classique avec le même nombre de paramètres
class SimpleLinear(nn.Module):
    def __init__(self, input_size, output_size):
        super(SimpleLinear, self).__init__()
        self.fc = nn.Linear(input_size, output_size)
    def forward(self, x):
        return self.fc(x)

# Example usage:

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    writer = SummaryWriter("2_Optim/highway_linear_compare")
        # Define model AND final classifier outside the loop

    from tp2_dataset import MNISTDataset

    # Téléchargement des données

    train_dataset = MNISTDataset()
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    output_size = 10  # MNIST: 10 classes
    input_size = 28 * 28

    model = HighwayNetwork(input_size=input_size, num_layers=400).to(device)

    final_highway_classifier = nn.Linear(input_size, output_size).to(device)

    # Nombre de paramètres du HighwayNetwork
    highway_params = sum(p.numel() for p in model.parameters()) # .numel() donne le nombre d'éléments dans le tenseur

    # Trouver la taille de sortie pour le modèle linéaire afin d'avoir un nombre de paramètres similaire

    # Définir la loss et l'optimiseur
    criterion = nn.CrossEntropyLoss()
    optimizer_highway = torch.optim.Adam(
        list(model.parameters()) + list(final_highway_classifier.parameters()), 
        lr=0.001
    )

    nb_epochs = 500

    # Training loop for Highway Network
    start_time_highway = time.time()
    for epoch in range(nb_epochs):
        print(f"[Highway] Epoch {epoch+1}/{nb_epochs}")
        batch = next(iter(train_loader))
        images, labels = batch
        images = images.view(images.size(0), -1).to(device)
        labels = labels.to(device)

        optimizer_highway.zero_grad()
        features = model(images)
        logits_highway = final_highway_classifier(features)
        loss_highway = criterion(logits_highway, labels)
        loss_highway.backward()
        optimizer_highway.step()

        writer.add_scalar('Loss/Highway', loss_highway.item(), epoch)
    end_time_highway = time.time()
    print(f"Highway Network training time: {end_time_highway - start_time_highway:.2f} seconds")

    # Clear the highway model from memory
    del model
    del final_highway_classifier
    torch.cuda.empty_cache()

    linear_model = SimpleLinear(input_size, output_size).to(device)

    linear_params = lambda out: input_size * out + out  # poids + biais
    optimizer_linear = torch.optim.Adam(linear_model.parameters(), lr=0.001)


    # Training loop for Linear Model
    start_time_linear = time.time()
    for epoch in range(nb_epochs):
        print(f"[Linear] Epoch {epoch+1}/{nb_epochs}")
        batch = next(iter(train_loader))
        images, labels = batch
        images = images.view(images.size(0), -1).to(device)
        labels = labels.to(device)

        optimizer_linear.zero_grad()
        outputs_linear = linear_model(images)
        loss_linear = criterion(outputs_linear, labels)
        loss_linear.backward()
        optimizer_linear.step()

        writer.add_scalar('Loss/Linear', loss_linear.item(), epoch)
    end_time_linear = time.time()
    print(f"Linear Model training time: {end_time_linear - start_time_linear:.2f} seconds")
