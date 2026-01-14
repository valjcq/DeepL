import logging
import re
from pathlib import Path
from tqdm import tqdm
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


class linear_classifier(nn.Module):
    """
    Modèle de classifieur linéaire simple avec embeddings pré-entraînés
    """
    def __init__(self, embeddings, num_classes, hidden_size=None):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(
            torch.FloatTensor(embeddings), freeze=True)
        if hidden_size is None:
            self.fc = nn.Linear(self.embedding.embedding_dim, num_classes)
        elif isinstance(hidden_size, int):
            self.fc = nn.Sequential(
                nn.Linear(self.embedding.embedding_dim, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, num_classes)
            )
        elif isinstance(hidden_size, (list, tuple)):
            layers = []
            input_size = self.embedding.embedding_dim
            for hs in hidden_size:
                layers.append(nn.Linear(input_size, hs))
                layers.append(nn.ReLU())
                input_size = hs
            layers.append(nn.Linear(input_size, num_classes))
            self.fc = nn.Sequential(*layers)
        else:
            raise ValueError("hidden_size must be None, int, list or tuple")

    def forward(self, x):
        # We sum the embeddings of the words in the sentence
        x = self.embedding(x).mean(dim=1)
        x = self.fc(x)
        return x


def evaluate_model(model, test_data):
    """Évalue le modèle sur les données de test"""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in test_data:
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = 100 * correct / total
    logging.info(f"Test Accuracy: {accuracy:.2f}%")


def train_model(model,
                train_data,
                test_data,
                epochs=5,
                lr=0.001,
                criterion=nn.CrossEntropyLoss()):
    """Entraîne le modèle sur les données d'entraînement et évalue sur les données de test"""

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for inputs, labels in tqdm(train_data, desc=f"Epoch {epoch+1}/{epochs}"):
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_data)
        logging.info(f"Epoch {epoch+1}, Loss: {avg_loss:.4f}")

        evaluate_model(model, test_data)


class AttentionClassifier(nn.Module):
    """
    Modèle de classifieur avec mécanisme d'attention simple

    On va associer chaque embedding de mot à un poids d'attention
    """
    def __init__(self, embeddings, num_classes, hidden_size=None):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(
            torch.FloatTensor(embeddings), freeze=True)
        self.attention_fc = nn.Linear(self.embedding.embedding_dim, 1)  # Pour calculer les scores d'attention
        if hidden_size is None:
            self.fc = nn.Linear(self.embedding.embedding_dim, num_classes)
        elif isinstance(hidden_size, int):
            self.fc = nn.Sequential(
                nn.Linear(self.embedding.embedding_dim, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, num_classes)
            )
        elif isinstance(hidden_size, (list, tuple)):
            layers = []
            input_size = self.embedding.embedding_dim
            for hs in hidden_size:
                layers.append(nn.Linear(input_size, hs))
                layers.append(nn.ReLU())
                input_size = hs
            layers.append(nn.Linear(input_size, num_classes))
            self.fc = nn.Sequential(*layers)

    def forward(self, x):
        emb = self.embedding(x)  # (batch_size, seq_len, embed_dim)
        attn_weights = F.softmax(self.attention_fc(emb).squeeze(-1), dim=1)  # (batch_size, seq_len)
        # We compute the weighted sum of embeddings
        # (bmm does the matrix multiplication for each batch)
        attn_applied = torch.bmm(attn_weights.unsqueeze(1), emb).squeeze(1)  # (batch_size, embed_dim)
        x = self.fc(attn_applied)
        return x


class AttentionClassifierQueryadapt(nn.Module):
    """
    Modèle de classifieur avec mécanisme d'attention basé sur une query adapté a la phrase

    On utilise une couche linéaire pour transformer la moyenne des embeddings de la phrase en une query
    On utilisera la query ensuite pour calculer les scores d'attention en la multipliant avec les embeddings des mots
    """
    def __init__(self, embeddings, num_classes, hidden_size=None):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(
            torch.FloatTensor(embeddings), freeze=True)
        self.query_fc = nn.Linear(self.embedding.embedding_dim, self.embedding.embedding_dim)
        if hidden_size is None:
            self.fc = nn.Linear(self.embedding.embedding_dim, num_classes)
        elif isinstance(hidden_size, int):
            self.fc = nn.Sequential(
                nn.Linear(self.embedding.embedding_dim, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, num_classes)
            )
        elif isinstance(hidden_size, (list, tuple)):
            layers = []
            input_size = self.embedding.embedding_dim
            for hs in hidden_size:
                layers.append(nn.Linear(input_size, hs))
                layers.append(nn.ReLU())
                input_size = hs
            layers.append(nn.Linear(input_size, num_classes))
            self.fc = nn.Sequential(*layers)

    def forward(self, x):
        emb = self.embedding(x)  # (batch_size, seq_len, embed_dim)
        # Compute the query as the transformed mean of embeddings
        query = self.query_fc(emb.mean(dim=1)).unsqueeze(-1)  # (batch_size, embed_dim, 1)
        attn_scores = torch.bmm(emb, query).squeeze(-1)  # (batch_size, seq_len)
        attn_weights = F.softmax(attn_scores, dim=1)  # (batch_size, seq_len)
        # We compute the weighted sum of embeddings
        attn_applied = torch.bmm(attn_weights.unsqueeze(1), emb).squeeze(1)  # (batch_size, embed_dim)
        x = self.fc(attn_applied)
        return x

linear = False
attention = False
attention_second = True

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    word2id, embeddings, train_dataset, test_dataset = get_imdb_data(
        embedding_size=50)

    if linear:
        model_one_linear = linear_classifier(embeddings, num_classes=len(IMDB_CLASSES))
        evaluate_model(model_one_linear, test_dataset)
        train_model(model_one_linear, train_dataset, test_dataset, epochs=5, lr=0.001)

        model_two_hidden = linear_classifier(embeddings, num_classes=len(IMDB_CLASSES), hidden_size=[100, 50])
        evaluate_model(model_two_hidden, test_dataset)
        train_model(model_two_hidden, train_dataset, test_dataset, epochs=5, lr=0.001)

    elif attention:

        model_attention = AttentionClassifier(embeddings, num_classes=len(IMDB_CLASSES), hidden_size=100)
        evaluate_model(model_attention, test_dataset)
        train_model(model_attention, train_dataset, test_dataset, epochs=5, lr=0.001)

        model_attention_deep = AttentionClassifier(embeddings, num_classes=len(IMDB_CLASSES), hidden_size=[100, 50])
        evaluate_model(model_attention_deep, test_dataset)
        train_model(model_attention_deep, train_dataset, test_dataset, epochs=5, lr=0.001)
    
    elif attention_second:

        model_attention_query = AttentionClassifierQueryadapt(embeddings, num_classes=len(IMDB_CLASSES), hidden_size=100)
        evaluate_model(model_attention_query, test_dataset)
        train_model(model_attention_query, train_dataset, test_dataset, epochs=5, lr=0.001)

        model_attention_query_deep = AttentionClassifierQueryadapt(embeddings, num_classes=len(IMDB_CLASSES), hidden_size=[100, 50])
        evaluate_model(model_attention_query_deep, test_dataset)
        train_model(model_attention_query_deep, train_dataset, test_dataset, epochs=5, lr=0.001)