import logging

from torch.nn.modules.pooling import MaxPool1d
logging.basicConfig(level=logging.INFO)

import heapq
from pathlib import Path
import gzip

from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
import sentencepiece as spm

from tp7_preprocess import TextDataset

# Utiliser tp8_preprocess pour générer le vocabulaire BPE et
# le jeu de donnée dans un format compact

# --- Configuration

# Taille du vocabulaire
vocab_size = 1000
MAINDIR = Path(__file__).parent

# Chargement du tokenizer

tokenizer = spm.SentencePieceProcessor()
tokenizer.Load(f"wp{vocab_size}.model")
ntokens = len(tokenizer)

def loaddata(mode):
    with gzip.open(f"{mode}-{vocab_size}.pth", "rb") as fp:
        return torch.load(fp, weights_only=False)


train = loaddata("train")
TRAIN_BATCHSIZE=500
TEST_BATCHSIZE=500


# --- Chargements des jeux de données train, validation et test

val_size = 1000
test_size = 10000
train_size = len(train) - val_size -test_size
train, val, test = torch.utils.data.random_split(train, [train_size, val_size,test_size])

logging.info("Datasets: train=%d, val=%d, test=%d", train_size, val_size, len(test))
logging.info("Vocabulary size: %d", vocab_size)
train_iter = torch.utils.data.DataLoader(train, batch_size=TRAIN_BATCHSIZE, collate_fn=TextDataset.collate)
val_iter = torch.utils.data.DataLoader(val, batch_size=TEST_BATCHSIZE, collate_fn=TextDataset.collate)
test_iter = torch.utils.data.DataLoader(test, batch_size=TEST_BATCHSIZE, collate_fn=TextDataset.collate)

# --- Exploration de la structure des données ---
# Les entrées sont de taille (batch_size, seq_len)
# Les sorties sont de taille (batch_size,)
# il y a donc une seule étiquette par séquence, qui indique le sentiment de la séquence entière


# --- test en prenant la classe la plus fréquente ---
def test_most_frequent_class(test_iter):
    total = 0
    correct = 0
    class_counts = {}
    for inputs, targets in test_iter:
        for t in targets.tolist():
            class_counts[t] = class_counts.get(t, 0) + 1
    most_frequent_class = max(class_counts.items(), key=lambda x: x[1])[0]
    for inputs, targets in test_iter:
        predictions = torch.full_like(targets, most_frequent_class)
        correct += (predictions == targets).sum().item()
        total += targets.size(0)
    accuracy = correct / total
    logging.info("Most frequent class: %d with accuracy %.4f", most_frequent_class, accuracy)


test_most_frequent_class(test_iter)

# --- Construire architecture d'un CNN de classification ---

class CNNTextClassifier(nn.Module):
    def __init__(self,
                 ntokens: int, 
                 embed_dim: int, 
                 num_classes: int, 
                 kernel_size=3, 
                 num_channels=100,
                 nb_layers=1,
                 stride=1):
        super(CNNTextClassifier, self).__init__()
        # Embedding layer (on transforme les indices de tokens en vecteurs denses)
        self.embedding = nn.Embedding(ntokens, embed_dim)
        # On applique une convolution 1D suivie d'un max-pooling global
        self.conv1d_layer1 = nn.Conv1d(in_channels=embed_dim, out_channels=num_channels,
                                      kernel_size=kernel_size, stride=stride)
        self.convs = nn.ModuleList()
        self.convs.append(self.conv1d_layer1)
        for _ in range(nb_layers - 1):
            conv = nn.Conv1d(in_channels=num_channels, out_channels=num_channels,
                             kernel_size=kernel_size, stride=stride)
            self.convs.append(conv)
        # Couche fully connected pour la classification
        self.fc = nn.Linear(num_channels, num_classes)

    def forward(self, x):
        # x: (batch_size, seq_len)
        x = self.embedding(x)  # (batch_size, seq_len, embed_dim)
        x = x.transpose(1, 2)  # (batch_size, embed_dim, seq_len)
        for conv in self.convs:
            x = conv(x)  # (batch_size, num_channels, L_out)
            x = nn.functional.relu(x)
        x = nn.functional.max_pool1d(x, kernel_size=x.size(2)).squeeze(2)  # (batch_size, num_channels)
        x = self.fc(x)  # (batch_size, num_classes)
        return x

model = CNNTextClassifier(ntokens=ntokens, embed_dim=30, num_classes=3,
                          kernel_size=3, num_channels=40, nb_layers=2)
logging.info(model)
# --- Entraînement et évaluation ---
num_epochs = 5
lr = 0.001
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=lr)

for epoch in range(num_epochs):
    model.train()
    logging.info(f"Starting epoch {epoch+1}/{num_epochs}")
    total_loss = 0
    for inputs, targets in tqdm(train_iter, unit=" batches"):
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    # Validation
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in val_iter:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
    accuracy = correct / total
    logging.info(f"Validation Accuracy: {accuracy:.4f}")
