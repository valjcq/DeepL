from utils import RNN, device,SampleMetroDataset
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Nombre de stations utilisé
CLASSES = 10
#Longueur des séquences
LENGTH = 10
# Dimension de l'entrée (1 (in) ou 2 (in/out))
DIM_INPUT = 2
#Taille du batch
BATCH_SIZE = 32

PATH = "data/"


matrix_train, matrix_test = torch.load(open(PATH+"hzdataset.pch","rb"))
ds_train = SampleMetroDataset(matrix_train[:, :, :CLASSES, :DIM_INPUT], length=LENGTH)
ds_test = SampleMetroDataset(matrix_test[:, :, :CLASSES, :DIM_INPUT], length=LENGTH, stations_max=ds_train.stations_max)
data_train = DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True)
data_test = DataLoader(ds_test, batch_size=BATCH_SIZE, shuffle=False)

dim_hidden = 10

if __name__ == "__main__":
    model_RNN = RNN(dim_x=DIM_INPUT,
                dim_h=dim_hidden,
                batch_size=BATCH_SIZE,
                device=device).to(device)
    decoder = nn.Linear(dim_hidden, CLASSES).to(device)
    optimizer = torch.optim.AdamW(list(model_RNN.parameters()) + list(decoder.parameters()), lr=0.005)
    criterion = torch.nn.CrossEntropyLoss()
    EPOCHS = 100

    for epoch in range(EPOCHS):
        model_RNN.train()
        decoder.train()
        train_loss = 0
        for i, (x, station) in enumerate(data_train):
            x, station = x.to(device), station.to(device)
            x = x.permute(1, 0, 2)  # [length, n_batch, dim_x]
            h = model_RNN.forward(x, return_sequences=False)  # [batch, dim_h]
            y_pred = decoder(h)
            y_true = station
            loss = criterion(y_pred, y_true)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= (i + 1)

        model_RNN.eval()
        test_loss = 0
        cout0_1 = 0
        with torch.no_grad():
            for i, (x, station) in enumerate(data_test):
                x, station = x.to(device), station.to(device)
                x = x.permute(1, 0, 2)  # [length, n_batch, dim_x]
                h = model_RNN.forward(x, return_sequences=False)  # [batch, dim_h]
                y_pred = decoder(h)
                predicted_classes = torch.argmax(y_pred, dim=1)
                y_true = station
                loss = criterion(y_pred, y_true)
                test_loss += loss.item()
                cout0_1 += (predicted_classes != station).sum().item()
            cout0_1 /= (i + 1)
            test_loss /= (i + 1)
        
        print(f"cout 0-1: {cout0_1:.4f}")
        print(f"Epoch {epoch+1}/{EPOCHS}, Train Loss: {train_loss:.4f}, Test Loss: {test_loss:.4f}")
