import itertools
import logging
from tqdm import tqdm

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import torch
from typing import List
import time
from conllu import parse_incr

logging.basicConfig(level=logging.INFO)

DATA_PATH = "5_POST/data/"


# Format de sortie décrit dans
# https://pypi.org/project/conllu/


class Vocabulary:
    """Permet de gérer un vocabulaire.

    En test, il est possible qu'un mot ne soit pas dans le
    vocabulaire : dans ce cas le token "__OOV__" est utilisé.
    Attention : il faut tenir compte de cela lors de l'apprentissage !

    Utilisation:

    - en train, utiliser v.get("blah", adding=True) pour que le mot soit ajouté
      automatiquement s'il n'est pas connu
    - en test, utiliser v["blah"] pour récupérer l'ID du mot (ou l'ID de OOV)
    """

    OOVID = 1
    PAD = 0

    def __init__(self, oov: bool):
        """oov : autorise ou non les mots OOV"""
        self.oov = oov
        self.id2word = ["PAD"]
        self.word2id = {"PAD": Vocabulary.PAD}
        if oov:
            self.word2id["__OOV__"] = Vocabulary.OOVID
            self.id2word.append("__OOV__")

    def __getitem__(self, word: str):
        if self.oov:
            return self.word2id.get(word, Vocabulary.OOVID)
        return self.word2id[word]

    def get(self, word: str, adding=True):
        try:
            return self.word2id[word]
        except KeyError:
            if adding:
                wordid = len(self.id2word)
                self.word2id[word] = wordid
                self.id2word.append(word)
                return wordid
            if self.oov:
                return Vocabulary.OOVID
            raise

    def __len__(self):
        return len(self.id2word)

    def getword(self, idx: int):
        if idx < len(self):
            return self.id2word[idx]
        return None

    def getwords(self, idx: List[int]):
        return [self.getword(i) for i in idx]


class TaggingDataset:
    def __init__(self, data, words: Vocabulary, tags: Vocabulary, adding=True):
        self.sentences = []
        for s in data:
            self.sentences.append(
                (
                    [words.get(token["form"], adding) for token in s],
                    [tags.get(token["upostag"], adding) for token in s],
                )
            )

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, ix):
        return self.sentences[ix]


def collate_fn(batch):
    """Collate using pad_sequence"""
    return tuple(
        pad_sequence([torch.LongTensor(b[j]) for b in batch], batch_first=True) for j in range(2)
    )


logging.info("Loading datasets...")
words = Vocabulary(True)
tags = Vocabulary(False)

data_file = open(DATA_PATH + "fr_gsd-ud-train.conllu", encoding="utf-8")
train_data = TaggingDataset(parse_incr(data_file), words, tags, True)

data_file = open(DATA_PATH + "fr_gsd-ud-dev.conllu", encoding="utf-8")
dev_data = TaggingDataset(parse_incr(data_file), words, tags, True)

data_file = open(DATA_PATH + "fr_gsd-ud-test.conllu", encoding="utf-8")
test_data = TaggingDataset(parse_incr(data_file), words, tags, False)


logging.info("Vocabulary size: %d", len(words))


BATCH_SIZE = 100

train_loader = DataLoader(
    train_data, collate_fn=collate_fn, batch_size=BATCH_SIZE, shuffle=True
)
dev_loader = DataLoader(dev_data, collate_fn=collate_fn, batch_size=BATCH_SIZE)
test_loader = DataLoader(test_data, collate_fn=collate_fn, batch_size=BATCH_SIZE)

embedding_dim = 90
hid_dim = 64
learning_rate = 0.0005

embedding = nn.Embedding(
    num_embeddings=len(words), embedding_dim=embedding_dim, padding_idx=Vocabulary.PAD
)
decode_layer = nn.Linear(hid_dim, len(tags))
model = nn.LSTM(input_size=embedding_dim, hidden_size=hid_dim, num_layers=1, batch_first=True)
criterion = nn.CrossEntropyLoss(ignore_index=Vocabulary.PAD)

# optimizer
opt = optim.AdamW(list(model.parameters()) + list(decode_layer.parameters()), lr=learning_rate)

if __name__ == "__main__":
    for epoch in range(30):
        for X, Y in train_loader:
            # X = [batch_size, len_seq]
            # Do the embedding
            X_emb = embedding.forward(X)
            # X_emb = [batch_size, len_seq, emb_dim]

            # pass Forward
            output, (h_n, c_n) = model(X_emb)
            logits = decode_layer(output)  # [batch_size, seq_len, num_tags]

            # prediction of tag
            preds = torch.argmax(logits, dim=-1)

            # loss
            c_loss = criterion(
                logits.view(-1, logits.shape[-1]), Y.view(-1)
            )  # flatten the tensors (batch_size * seq_len, num_tags)
            c_loss.backward()

            opt.step()
            opt.zero_grad()
        if epoch % 5 == 0:
            with torch.no_grad():
                nb_batch = 0
                sum_loss = 0
                for X, Y in dev_loader:
                    nb_batch += 1
                    # X = [batch_size, len_seq]
                    # Do the embedding
                    X_emb = embedding.forward(X)
                    # X_emb = [batch_size, len_seq, emb_dim]

                    # pass Forward
                    output, (h_n, c_n) = model(X_emb)
                    logits = decode_layer(output)  # [batch_size, seq_len, num_tags]

                    # prediction of tag
                    preds = torch.argmax(logits, dim=-1)

                    # loss
                    c_loss = criterion(
                        logits.view(-1, logits.shape[-1]), Y.view(-1)
                    )  # flatten the tensors (batch_size * seq_len, num_tags)
                    sum_loss += c_loss
                print(f"Loss dev at epoch {epoch}:", float(sum_loss / nb_batch))

# Test on test_loader

with torch.no_grad():
    nb_batch = 0
    sum_loss = 0
    for X, Y in test_loader:
        nb_batch += 1
        # X = [batch_size, len_seq]
        # Do the embedding
        X_emb = embedding.forward(X)
        # X_emb = [batch_size, len_seq, emb_dim]

        # pass Forward
        output, (h_n, c_n) = model(X_emb)
        logits = decode_layer(output)  # [batch_size, seq_len, num_tags]

        # prediction of tag
        preds = torch.argmax(logits, dim=-1)

        # loss
        c_loss = criterion(
            logits.view(-1, logits.shape[-1]), Y.view(-1)
        )  # flatten the tensors (batch_size * seq_len, num_tags)
        sum_loss += c_loss
    print("Loss test:", float(sum_loss / nb_batch))

    # print some example
    X, Y = next(iter(test_loader))
    X_emb = embedding.forward(X)

    output, (h_n, c_n) = model(X_emb)
    logits = decode_layer(output)  # [batch_size, seq_len, num_tags]
    preds = torch.argmax(logits, dim=-1)

    for i in range(5):
        token_ids = X[i].tolist()
        mask = [tid != Vocabulary.PAD for tid in token_ids]

        words_list = words.getwords(token_ids)
        gold_tags = tags.getwords(Y[i].tolist())
        pred_tags = tags.getwords(preds[i].tolist())

        # filter out padding and unknowns
        tokens = [w for w, m in zip(words_list, mask) if m and w is not None and w != "PAD"]
        gold = [t for t, m in zip(gold_tags, mask) if m and t is not None and t != "PAD"]
        pred = [t for t, m in zip(pred_tags, mask) if m and t is not None and t != "PAD"]

        sentence = " ".join(tokens)
        gold_str = " ".join(gold)
        pred_str = " ".join(pred)

        print(f"Sentence {i+1}: {sentence}")
        print(f"Gold tags: {gold_str}")
        print(f"Pred tags: {pred_str}\n")
