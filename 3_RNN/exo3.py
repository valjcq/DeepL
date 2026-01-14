from utils import RNN, device, ForecastMetroDataset

from torch.utils.data import  DataLoader
import torch
import numpy as _np

# Nombre de stations utilisé
CLASSES = 30
#Longueur des séquences
LENGTH = 20
# Dimension de l'entrée (1 (in) ou 2 (in/out))
DIM_INPUT = 2
#Taille du batch
BATCH_SIZE = 32

PATH = "data/"


matrix_train, matrix_test = torch.load(open(PATH+"hzdataset.pch", "rb"))
ds_train = ForecastMetroDataset(
    matrix_train[:, :, :CLASSES, :DIM_INPUT], length=LENGTH)
ds_test = ForecastMetroDataset(
    matrix_test[:, :, :CLASSES, :DIM_INPUT], length=LENGTH, stations_max=ds_train.stations_max)
data_train = DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True)
data_test = DataLoader(ds_test, batch_size=BATCH_SIZE, shuffle=False)

if __name__ == "__main__":
    # X = [batch_size, seq_len, nb_stations, dim_input]
    model_RNN = RNN(dim_x=DIM_INPUT  * CLASSES, # we flatten the station and input dimensions
                dim_h=10,
                batch_size=BATCH_SIZE,
                device=device).to(device)
    decoder = torch.nn.Linear(10, DIM_INPUT * CLASSES).to(device)
    optimizer = torch.optim.AdamW(list(model_RNN.parameters()) + list(decoder.parameters()), lr=0.001)
    criterion = torch.nn.MSELoss()
    EPOCHS = 100

    for epoch in range(EPOCHS):
        model_RNN.train()
        total_loss = 0
        for X, Y in data_train:
            X = X.to(device)
            Y = Y.to(device)
            batch_size, seq_len, nb_stations, dim_input = X.size()
            X = X.view(batch_size, seq_len, nb_stations * dim_input)  # flatten stations and input dimensions
            optimizer.zero_grad()
            output = model_RNN(X, return_sequences=True)
            output = decoder(output)
            loss = criterion(output, Y.view(batch_size, seq_len, nb_stations * dim_input))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(data_train)
        print(f"Epoch {epoch+1}/{EPOCHS}, Training Loss: {avg_loss:.4f}")
        model_RNN.eval()
        total_loss = 0
        with torch.no_grad():
            for X, Y in data_test:
                X = X.to(device)
                Y = Y.to(device)
                batch_size, seq_len, nb_stations, dim_input = X.size()
                X = X.view(batch_size, seq_len, nb_stations * dim_input)  # flatten stations and input dimensions
                output = model_RNN(X, return_sequences=True)
                output = decoder(output)
                loss = criterion(output, Y.view(batch_size, seq_len, nb_stations * dim_input))
                total_loss += loss.item()
            avg_loss = total_loss / len(data_test)
            print(f"Epoch {epoch+1}/{EPOCHS}, Testing Loss: {avg_loss:.4f}")
