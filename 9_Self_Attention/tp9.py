
import math
import click
from torch.utils.tensorboard import SummaryWriter
import logging
import re
from pathlib import Path
from tqdm import tqdm
import time
import logging
import numpy as np
import torch.nn.functional as F
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

GLOVE_PATH = Path("data/glove")
DATASET_PATH = Path("data/aclImdb")
IMDB_CLASSES = ['neg', 'pos']


class FolderText(Dataset):
    """Dataset basé sur des dossiers (un par classe) et fichiers"""

    def __init__(self, classes, folder: Path, tokenizer, load=False):
        self.tokenizer = tokenizer
        self.files = []
        self.filelabels = []
        self.labels = {}
        for ix, key in enumerate(classes):
            self.labels[key] = ix

        for label in classes:
            for file in (folder / label).glob("*.txt"):
                self.files.append(file.read_text() if load else file)
                self.filelabels.append(self.labels[label])

    def __len__(self):
        return len(self.filelabels)

    def __getitem__(self, ix):
        s = self.files[ix]
        return self.tokenizer(s if isinstance(s, str) else s.read_text()), self.filelabels[ix]


def collate_fn(batch):
    """Custom collate function to handle variable-length sequences

    Args:
        batch: List of (text_indices, label) tuples

    Returns:
        padded_sequences: Tensor of shape (batch_size, max_seq_len)
        labels: Tensor of shape (batch_size,)
    """
    texts, labels = zip(*batch)

    # Convert to tensors if not already
    texts = [torch.tensor(t, dtype=torch.long) if not isinstance(t, torch.Tensor) else t for t in texts]
    labels = torch.tensor(labels, dtype=torch.long)

    # Pad sequences to the maximum length in the batch
    max_len = max(len(t) for t in texts)
    padded_texts = torch.zeros(len(texts), max_len, dtype=torch.long)

    for i, text in enumerate(texts):
        padded_texts[i, :len(text)] = text

    return padded_texts, labels


def get_imdb_data(embedding_size=50):
    """Renvoie l'ensemble des donnéees nécessaires pour l'apprentissage

    - dictionnaire word vers ID
    - embeddings (Glove)
    - DataSet (FolderText)

    """
    WORDS = re.compile(r"\S+")
    glove_fn = open(GLOVE_PATH / ("glove.6B.%dd.txt" % embedding_size))
    words, embeddings = [], []
    for line in glove_fn:
        values = line.split()
        words.append(values[0])
        embeddings.append([float(x) for x in values[1:]])

    OOVID = len(words)
    words.append("__OOV__")

    word2id = {word: ix for ix, word in enumerate(words)}
    embeddings = np.vstack((embeddings, np.zeros(embedding_size)))

    def tokenizer(t):
        return [word2id.get(x, OOVID) for x in re.findall(WORDS, t.lower())]

    logging.info("Loading embeddings")

    logging.info("Get the IMDB dataset")

    train_folder = FolderText(
        IMDB_CLASSES, DATASET_PATH / "train", tokenizer, load=False)
    test_folder = FolderText(
        IMDB_CLASSES, DATASET_PATH / "test", tokenizer, load=False)

    # Create DataLoaders with custom collate function
    train_loader = DataLoader(
        train_folder,
        batch_size=1,
        shuffle=True,
        collate_fn=collate_fn
    )

    test_loader = DataLoader(
        test_folder,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_fn
    )

    return word2id, embeddings, train_loader, test_loader


class SelfAttentionClassifier(nn.Module):
    """Classificateur utilisant de la self attention"""

    def __init__(self, embeddings, num_classes: int, residual=False, L=3):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(
            torch.FloatTensor(embeddings), freeze=True)
        embeddings_size = embeddings.shape[1]
        self.residual = residual
        self.query = nn.ModuleList([nn.Linear(embeddings_size, embeddings_size) for i in range(L)])
        self.key = nn.ModuleList([nn.Linear(embeddings_size, embeddings_size) for i in range(L)])
        self.value = nn.ModuleList([nn.Linear(embeddings_size, embeddings_size) for i in range(L)])
        self.classifier = nn.Linear(embeddings_size, num_classes)

    def forward(self, x):
        x = self.embedding(x)  # (B, T, D)

        for q, k, v in zip(self.query, self.key, self.value):
            Q = q(x)
            K = k(x)
            V = v(x)
            scores = torch.matmul(Q, K.transpose(-2, -1))
            attn_weights = F.softmax(scores, dim=-1)
            attn_output = torch.matmul(attn_weights, V)

            if self.residual:
                x = attn_output + x
            else:
                x = attn_output

        x = x.mean(dim=1)
        logits = self.classifier(x)
        return logits


logging.basicConfig(level=logging.INFO)

word2id, embeddings, train_dataset, test_dataset = get_imdb_data(
        embedding_size=50)


def train_model(model, train_dataset, test_dataset, epochs=5, lr=0.001):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for texts, labels in tqdm(train_dataset, desc=f"Epoch {epoch+1}/{epochs}"):
            texts, labels = texts.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(texts)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_dataset)
        logging.info(f"Epoch {epoch+1}, Loss: {avg_loss:.4f}")
        evaluate_model(model, test_dataset)


def evaluate_model(model, test_dataset):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for texts, labels in tqdm(test_dataset, desc="Evaluating"):
            texts, labels = texts.to(device), labels.to(device)
            outputs = model(texts)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = 100 * correct / total
    logging.info(f"Test Accuracy: {accuracy:.2f}%")


if __name__ == "__main__":
    model_attention = SelfAttentionClassifier(embeddings, num_classes=len(IMDB_CLASSES), residual=True, L=3)
    evaluate_model(model_attention, test_dataset)
    train_model(model_attention, train_dataset, test_dataset, epochs=5, lr=0.001)