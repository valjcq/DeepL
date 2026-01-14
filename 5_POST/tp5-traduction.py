import logging
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import torch
from torch.amp import autocast, GradScaler
from torch import nn, optim
from torch.nn.utils.rnn import pad_sequence
from torch.nn.utils.rnn import pack_padded_sequence
import unicodedata
import string
from tqdm import tqdm
from pathlib import Path
from typing import List
import os
import time
import re
import random
from torch.utils.tensorboard import SummaryWriter
import sentencepiece as spm

torch.backends.cudnn.enabled = False

# Tokenizer for English (source)
sp_eng = spm.SentencePieceProcessor(model_file='5_POST/data/spm_eng.model')

# Tokenizer for French (target)
sp_fra = spm.SentencePieceProcessor(model_file='5_POST/data/spm_fra.model')

# Get special token IDs from SentencePiece
PAD_ID = sp_eng.pad_id()  # Usually 0
if PAD_ID == -1:
    try:
        PAD_ID = sp_eng.piece_to_id("<pad>")
    except:
        PAD_ID = 0  # Default to 0 if not found
BOS_ID = sp_eng.bos_id()  # Usually 1 (beginning of sentence)
EOS_ID = sp_eng.eos_id()  # Usually 2 (end of sentence)
UNK_ID = sp_eng.unk_id()  # Usually 3 (unknown)

print(f"SentencePiece special tokens - PAD: {PAD_ID}, BOS: {BOS_ID}, EOS: {EOS_ID}, UNK: {UNK_ID}")
print(f"English vocab size: {sp_eng.vocab_size()}")
print(f"French vocab size: {sp_fra.vocab_size()}")

logging.basicConfig(level=logging.INFO)

FILE = "5_POST/data/en-fra.txt"

writer = SummaryWriter("/tmp/runs/tag-" + time.asctime())


def normalize(s):
    """Simple normalization - SentencePiece handles most of the tokenization"""
    return s.lower().strip()


class TradDataset:
    def __init__(self, data, max_len=100):
        self.sentences = []
        for s in tqdm(data.split("\n")):
            if len(s) < 1:
                continue
            parts = s.split("\t")
            if len(parts) < 2:
                continue
            orig, dest = parts[0], parts[1]
            orig, dest = normalize(orig), normalize(dest)

            # Encode using SentencePiece (it adds BOS/EOS automatically if trained that way)
            # We manually add EOS to be explicit
            ids_orig = sp_eng.encode(orig, out_type=int) + [EOS_ID]
            ids_dest = sp_fra.encode(dest, out_type=int) + [EOS_ID]

            # Skip long sequences
            if len(ids_orig) > max_len or len(ids_dest) > max_len:
                continue

            self.sentences.append(
                (
                    torch.tensor(ids_orig, dtype=torch.long),
                    torch.tensor(ids_dest, dtype=torch.long),
                )
            )

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, i):
        return self.sentences[i]


def collate_fn(batch):
    orig, dest = zip(*batch)
    o_len = torch.tensor([len(o) for o in orig])
    d_len = torch.tensor([len(d) for d in dest])

    orig_padded = pad_sequence(orig, batch_first=True, padding_value=PAD_ID)
    dest_padded = pad_sequence(dest, batch_first=True, padding_value=PAD_ID)

    return orig_padded, o_len, dest_padded, d_len


with open(FILE) as f:
    lines = f.readlines()

lines = [lines[x] for x in torch.randperm(len(lines))]
idxTrain = int(0.8 * len(lines))

MAX_LEN = 100
BATCH_SIZE = 32

datatrain = TradDataset("".join(lines[:idxTrain]), max_len=MAX_LEN)
datatest = TradDataset("".join(lines[idxTrain:]), max_len=MAX_LEN)

train_loader = DataLoader(
    datatrain, collate_fn=collate_fn, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
)
test_loader = DataLoader(
    datatest, collate_fn=collate_fn, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


class Encoder(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
        self.gru = nn.GRU(embedding_dim, hidden_dim, batch_first=True)

    def forward(self, src):
        embedded = self.embedding(src)
        _, hidden = self.gru(embedded)
        return hidden


class Decoder(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
        self.gru = nn.GRU(embedding_dim, hidden_dim, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)

    def forward_step(self, input_token, hidden):
        embedded = self.embedding(input_token)  # [B, T, E]
        output, hidden = self.gru(embedded, hidden)  # output: [B, T, H]
        output = self.fc_out(output)  # [B, T, vocab_size]
        return output, hidden

    def generate(self, hidden, batch_size, max_len=50, sos_token=None, eos_token=None):
        if sos_token is None:
            sos_token = BOS_ID
        if eos_token is None:
            eos_token = EOS_ID
            
        logits_list = []
        predicted_tokens_list = []
        inputs = torch.full((batch_size, 1), sos_token, dtype=torch.long, device=hidden.device)

        for _ in range(max_len):
            output, hidden = self.forward_step(inputs, hidden)
            logits = output.squeeze(1)  # [B, vocab_size]
            logits_list.append(logits)
            predicted_tokens = logits.argmax(dim=1, keepdim=True)  # [B, 1]
            predicted_tokens_list.append(predicted_tokens)
            inputs = predicted_tokens
        
        return logits_list, predicted_tokens_list


# === Hyperparamètres ===
embedding_dim = 128
hid_dim = 256
learning_rate = 0.001
epochs = 20
save_path = "checkpoints_sentencepiece"
save_path = "5_POST/" + save_path


encoder = Encoder(sp_eng.vocab_size(), embedding_dim, hid_dim, PAD_ID).to(device)
decoder = Decoder(sp_fra.vocab_size(), embedding_dim, hid_dim, PAD_ID).to(device)
criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
optimizer = optim.AdamW(list(encoder.parameters()) + list(decoder.parameters()), lr=learning_rate)

os.makedirs(save_path, exist_ok=True)
start_epoch = 0

# === Reprise automatique ===
if os.path.exists(f"{save_path}/encoder.pt"):
    print("Reprise du modèle précédent...")
    encoder.load_state_dict(torch.load(f"{save_path}/encoder.pt", weights_only=True))
    decoder.load_state_dict(torch.load(f"{save_path}/decoder.pt", weights_only=True))
    optimizer.load_state_dict(torch.load(f"{save_path}/optimizer.pt", weights_only=True))
    start_epoch = torch.load(f"{save_path}/training_state.pt", weights_only=True)["epoch"] + 1

# Training
pourcentage_teacher_forcing = 0.2
for epoch in range(start_epoch, epochs):
    encoder.train()
    decoder.train()
    total_loss = 0


    print(f"\n=== Epoch {epoch+1}/{epochs}) ===")
    for src, src_lengths, trg, trg_lengths in tqdm(train_loader, desc="Training"):
        src, trg = src.to(device), trg.to(device)
        optimizer.zero_grad()

        # random teacher forcing
        teacher_forcing = random.random() < pourcentage_teacher_forcing
        # Encodage
        hidden = encoder(src)
        if teacher_forcing:
            # Use teacher forcing: feed real target tokens as input
            input_tokens = trg[:, :-1]  # all tokens except the last
            target_tokens = trg[:, 1:]  # all tokens except the first
            logits, _ = decoder.forward_step(input_tokens, hidden)  # [B, T-1, V]
            # Flatten for loss
            loss = criterion(
                logits.reshape(-1, logits.size(-1)), 
                target_tokens.reshape(-1)
            )
        else:
            # Use model's own predictions
            batch_size = trg.size(0)
            target = trg[:, 1:]  # all tokens except BOS
            logits, _ = decoder.generate(hidden, batch_size=batch_size, max_len=target.size(1), 
                                        sos_token=BOS_ID, eos_token=EOS_ID)
            logits = torch.stack(logits, dim=1)  # [B, T, V]
            loss = criterion(
                logits.reshape(-1, logits.size(-1)), 
                target.reshape(-1)
            )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(decoder.parameters()), 1.0)
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"Loss moyenne (train): {avg_loss:.4f}")
    writer.add_scalar('Loss/train', avg_loss, epoch)

    # === Évaluation sur le jeu de test ===
    test_loss = 0
    encoder.eval()
    decoder.eval()
    with torch.no_grad():
        for src, src_lengths, trg, trg_lengths in test_loader:
            src, trg = src.to(device), trg.to(device)
            hidden = encoder(src)
            input_tokens = trg[:, :-1]
            target_tokens = trg[:, 1:]

            output, _ = decoder.forward_step(input_tokens, hidden)
            loss = criterion(
                output.reshape(-1, output.size(-1)), 
                target_tokens.reshape(-1)
            )
            test_loss += loss.item()
    avg_test_loss = test_loss / len(test_loader)
    print(f"Loss moyenne (test): {avg_test_loss:.4f}")
    writer.add_scalar('Loss/test', avg_test_loss, epoch)

    # === Sauvegarde ===
    torch.save(encoder.state_dict(), f"{save_path}/encoder.pt")
    torch.save(decoder.state_dict(), f"{save_path}/decoder.pt")
    torch.save(optimizer.state_dict(), f"{save_path}/optimizer.pt")
    torch.save({"epoch": epoch}, f"{save_path}/training_state.pt")

# Evaluation
print("\n=== EVALUATION FINALE ===")
encoder.eval()
decoder.eval()


def ids_to_sentence(seq, sp_model):
        """Convert token IDs back to text using SentencePiece"""
        # Filter out special tokens and convert to list
        if isinstance(seq, torch.Tensor):
            seq = seq.tolist()
        
        # Flatten if nested list from generate
        if seq and isinstance(seq[0], (list, torch.Tensor)):
            seq = [int(item.item() if isinstance(item, torch.Tensor) else item) 
                   for sublist in seq for item in (sublist if isinstance(sublist, list) else [sublist])]
        
        # Remove padding and special tokens, stop at EOS
        filtered_ids = []
        for idx in seq:
            if isinstance(idx, torch.Tensor):
                idx = int(idx.item())
            if idx == PAD_ID or idx == BOS_ID:
                continue
            if idx == EOS_ID:
                break
            filtered_ids.append(idx)
        
        # Decode using SentencePiece
        return sp_model.decode(filtered_ids)


with torch.no_grad():

    printed = 0
    max_print = 10

    for src, src_lengths, trg, trg_lengths in test_loader:
        src, trg = src.to(device), trg.to(device)
        hidden = encoder(src)  # [1, B, H]

        batch_size = src.size(0)
        for i in range(batch_size):
            if printed >= max_print:
                break

            # Take single example from batch
            hidden_i = hidden[:, i : i + 1, :]  # [1, 1, H]
            # Generate with correct tokens
            _, pred_ids = decoder.generate(
                hidden_i,
                batch_size=1,
                max_len=50,
                sos_token=BOS_ID,
                eos_token=EOS_ID,
            )

            src_sent = ids_to_sentence(src[i], sp_eng)
            true_sent = ids_to_sentence(trg[i], sp_fra)
            pred_sent = ids_to_sentence(pred_ids, sp_fra)

            print(f"\n--- Exemple {printed+1} ---")
            print("SRC   :", src_sent)
            print("VRAI  :", true_sent)
            print("PREDIT:", pred_sent)

            printed += 1

        if printed >= max_print:
            break

writer.close()