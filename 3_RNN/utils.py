import torch
import numpy
import torch.nn as nn
from torch.utils.data import Dataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

import torch
import torch.nn as nn

class RNN(nn.Module):
    def __init__(self,
                 dim_x,
                 dim_h,
                 batch_size,
                 device="cuda" if torch.cuda.is_available() else "cpu"):
        super().__init__()
        self.device = device
        self.act_function = nn.Tanh()
        self.batch_size = batch_size
        self.dim_x = dim_x
        self.dim_h = dim_h

        self.W_x = nn.Parameter(torch.randn(dim_x, dim_h))
        self.W_h = nn.Parameter(torch.randn(dim_h, dim_h))
        self.b = nn.Parameter(torch.randn(dim_h))

    def one_step(self, x_in, h_in):
        # x_in: [batch, dim_x]
        # h_in: [batch, dim_h]
        h_out = self.act_function(x_in @ self.W_x + h_in @ self.W_h + self.b)
        return h_out

    def forward(self, x, return_sequences=False):
        """
        x: [seq_len, batch, dim_x]
        return_sequences: if True, return output at each time step (many-to-many)
        """
        seq_len, batch, _ = x.size()
        h = torch.zeros(batch, self.dim_h, device=self.device)
        outputs = []

        for t in range(seq_len):
            h = self.one_step(x[t], h)
            if return_sequences:
                outputs.append(h)

        # Sortie finale
        if return_sequences:
            h_all = torch.stack(outputs, dim=0)  # [seq_len, batch, dim_h]
            return h_all
        else:
            return h


class SampleMetroDataset(Dataset):
    def __init__(self, data, length=20, stations_max=None):
        """
            * data : tenseur des données au format  Nb_days x Nb_slots x Nb_Stations x {In,Out}
            * length : longueur des séquences d'exemple
            * stations_max : normalisation à appliquer
        """
        self.data, self.length= data, length
        ## Si pas de normalisation passée en entrée, calcul du max du flux entrant/sortant
        self.stations_max = stations_max if stations_max is not None else torch.max(self.data.view(-1,self.data.size(2),self.data.size(3)),0)[0]
        ## Normalisation des données
        self.data = self.data / self.stations_max
        self.nb_days, self.nb_timeslots, self.classes = self.data.size(0), self.data.size(1), self.data.size(2)

    def __len__(self):
        ## longueur en fonction de la longueur considérée des séquences
        return self.classes*self.nb_days*(self.nb_timeslots - self.length)

    def __getitem__(self,i):
        ## transformation de l'index 1d vers une indexation 3d
        ## renvoie une séquence de longueur length et l'id de la station.
        station = i // ((self.nb_timeslots-self.length) * self.nb_days)
        i = i % ((self.nb_timeslots-self.length) * self.nb_days)
        timeslot = i // self.nb_days
        day = i % self.nb_days
        return self.data[day,timeslot:(timeslot+self.length),station],station


class ForecastMetroDataset(Dataset):
    def __init__(self, data, length=20, stations_max=None):
        """
            * data : tenseur des données au format  Nb_days x Nb_slots x Nb_Stations x {In,Out}
            * length : longueur des séquences d'exemple
            * stations_max : normalisation à appliquer
        """
        self.data, self.length= data,length
        ## Si pas de normalisation passée en entrée, calcul du max du flux entrant/sortant
        self.stations_max = stations_max if stations_max is not None else torch.max(self.data.view(-1,self.data.size(2),self.data.size(3)),0)[0]
        ## Normalisation des données
        self.data = self.data / self.stations_max
        self.nb_days, self.nb_timeslots, self.classes = self.data.size(0), self.data.size(1), self.data.size(2)

    def __len__(self):
        ## longueur en fonction de la longueur considérée des séquences
        return self.nb_days*(self.nb_timeslots - self.length)

    def __getitem__(self,i):
        ## Transformation de l'indexation 1d vers indexation 2d
        ## renvoie x[d,t:t+length-1,:,:], x[d,t+1:t+length,:,:]
        timeslot = i // self.nb_days
        day = i % self.nb_days
        return self.data[day,timeslot:(timeslot+self.length-1)],self.data[day,(timeslot+1):(timeslot+self.length)]

