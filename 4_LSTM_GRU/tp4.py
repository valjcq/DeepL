
import torch
import torch.nn.functional as F
import torch.nn as nn
import os
import numpy as np
from torch.nn import CrossEntropyLoss
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from textloader import TextDataset, lettre2id, LETTRES, pad_collate_fn, id2lettre
from generate import generate, generate_beam, generate_beam_nucleus


DATA_PATH = "data/trump_full_speech.txt"


def maskedCrossEntropy(output, target, padcar):
    """
    output: [batch, seq, vocab_size]
    target: [batch, seq]
    """
    vocab_size = output.size(-1)
    mask = target != padcar  # [batch, seq]
    output = output[mask]    # [N_valid, vocab_size]
    target = target[mask]    # [N_valid]
    loss = F.cross_entropy(output, target)
    return loss


class RNN_trump(nn.Module):
    def __init__(self, dim_emb, dim_h, batch_size, dim_y):
        super().__init__()
        self.dim_emb = dim_emb
        self.dim_h = dim_h
        self.dim_y = dim_y
        self.batch_size = batch_size

        # RNN parameters
        self.W_x = nn.Parameter(torch.randn(dim_emb, dim_h) * 0.1)
        self.W_h = nn.Parameter(torch.randn(dim_h, dim_h) * 0.1)
        self.b_h = nn.Parameter(torch.zeros(dim_h))

        # Decoder (hidden → vocab logits)
        self.decoder = nn.Linear(dim_h, dim_y)

    def one_step(self, x_in, h_in):
        # x_in: (batch, dim_x)
        h_out = torch.tanh(x_in @ self.W_x + h_in @ self.W_h + self.b_h)
        return h_out

    def forward(self, x):
        batch_size, length, emb_size = x.shape
        h = torch.zeros(batch_size, self.dim_h, device=x.device)
        outputs = []
        for t in range(length):
            x_t = x[:, t, :]
            h = self.one_step(x_t, h)
            outputs.append(h.unsqueeze(1))
        h_seq = torch.cat(outputs, dim=1)  # (batch, length, dim_h)
        logits = self.decoder(h_seq)
        return logits  # (batch, length, vocab_size)



    def __init__(self, dim_emb, dim_h, batch_size, dim_y):
class LSTM(nn.Module):
    def __init__(self, dim_emb, dim_h, dim_y):
        super().__init__()
        self.dim_emb, self.dim_h, self.dim_y = dim_emb, dim_h, dim_y
        self.W_i = nn.Parameter(torch.empty(dim_emb + dim_h, dim_h))
        self.W_c = nn.Parameter(torch.empty(dim_emb + dim_h, dim_h))
        self.W_o = nn.Parameter(torch.empty(dim_emb + dim_h, dim_h))

        self.b_f = nn.Parameter(torch.zeros(dim_h))
        self.b_i = nn.Parameter(torch.zeros(dim_h))
        self.b_c = nn.Parameter(torch.zeros(dim_h))
        self.b_o = nn.Parameter(torch.zeros(dim_h))

        self.decoder = nn.Linear(dim_h, dim_y)

        # Xavier init
        for name, param in self.named_parameters():
            if "W_" in name:
                nn.init.xavier_uniform_(param)
        nn.init.constant_(self.b_f, 1.0)

    def one_step(self, x_t, h_prev, c_prev):
        combined = torch.cat([x_t, h_prev], dim=1)
        f_t = torch.sigmoid(combined @ self.W_f + self.b_f)
        i_t = torch.sigmoid(combined @ self.W_i + self.b_i)
        g_t = torch.tanh(combined @ self.W_c + self.b_c)
        c_t = f_t * c_prev + i_t * g_t
        o_t = torch.sigmoid(combined @ self.W_o + self.b_o)
        h_t = o_t * torch.tanh(c_t)
        return h_t, c_t

    def forward(self, x):
        batch, length, _ = x.shape
        h = x.new_zeros(batch, self.dim_h)
        c = x.new_zeros(batch, self.dim_h)
        outputs = []
        for t in range(length):
            h, c = self.one_step(x[:, t, :], h, c)
            outputs.append(h.unsqueeze(1))
        h_seq = torch.cat(outputs, dim=1)
        logits = self.decoder(h_seq)
        return logits  # (batch, length, vocab_size)


class GRU(nn.Module):
    pass  # TODO:  Implémenter un GRU


dim_emb = 128
dim_h = 128
batch_size = 32

learning_rate = 0.001

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
rnn_model = RNN_trump(dim_emb=dim_emb, dim_h=dim_h, batch_size=batch_size, dim_y=len(LETTRES)+2).to(device)
lstm_model = LSTM(dim_emb=dim_emb, dim_h=dim_h, batch_size=batch_size, dim_y=len(LETTRES)+2).to(device)
emb_rnn = nn.Embedding(len(LETTRES)+2, dim_emb).to(device)
emb_lstm = nn.Embedding(len(LETTRES)+2, dim_emb).to(device)
optimizer_rnn = torch.optim.AdamW(list(rnn_model.parameters()) + list(emb_rnn.parameters()), lr=learning_rate)
optimizer_lstm = torch.optim.AdamW(list(lstm_model.parameters()) + list(emb_lstm.parameters()), lr=learning_rate)
writer = SummaryWriter()  # Tensorboard writer
dataset = TextDataset(open(DATA_PATH).read(), maxsent=10000, maxlen=200)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True, collate_fn=pad_collate_fn)
padcar = lettre2id['<PAD>']
eoscar = lettre2id['<EOS>']
import glob

checkpoint_dir = '4_LSTM_GRU/checkpoint'
checkpoint_files = glob.glob(os.path.join(checkpoint_dir, 'epoch_*.pt'))
if checkpoint_files:
    # Find the latest checkpoint by epoch number
    def extract_epoch(path):
        import re
        match = re.search(r'epoch_(\d+)\.pt', path)
        return int(match.group(1)) if match else -1
    latest_ckpt = max(checkpoint_files, key=extract_epoch)
    checkpoint = torch.load(latest_ckpt)
    
    Rnn_model.load_state_dict(checkpoint['rnn_model_state_dict'])
    Lstm_model.load_state_dict(checkpoint['lstm_model_state_dict'])
    embRnn.load_state_dict(checkpoint['rnn_emb_state_dict'])
    embLstm.load_state_dict(checkpoint['lstm_emb_state_dict'])
    optimizerRnn.load_state_dict(checkpoint['optimizer_rnn_state_dict'])
for epoch in range(start_epoch, 20):
    rnn_loss_sum = 0.0
    lstm_loss_sum = 0.0
    num_batches = 0
    for i, batch in enumerate(dataloader):
        batch = batch.to(device)
        inputs = batch.T
        x_in = inputs[:, :-1]
        x_out = inputs[:, 1:]

        # === RNN Training ===
        optimizer_rnn.zero_grad()
        embedded_rnn = emb_rnn(x_in)
        logits_rnn = rnn_model(embedded_rnn)
        loss_rnn = maskedCrossEntropy(logits_rnn, x_out, padcar)
        loss_rnn.backward()
        torch.nn.utils.clip_grad_norm_(
            list(rnn_model.parameters()) + list(emb_rnn.parameters()), 
            max_norm=5.0
        )
        optimizer_rnn.step()

        # === LSTM Training ===
        optimizer_lstm.zero_grad()
        embedded_lstm = emb_lstm(x_in)
        logits_lstm = lstm_model(embedded_lstm)
        loss_lstm = maskedCrossEntropy(logits_lstm, x_out, padcar)
        loss_lstm.backward()
        torch.nn.utils.clip_grad_norm_(
            list(lstm_model.parameters()) + list(emb_lstm.parameters()), 
            max_norm=5.0
        )
        optimizer_lstm.step()

        rnn_loss_sum += loss_rnn.item()
        lstm_loss_sum += loss_lstm.item()
        num_batches += 1

        if i % 100 == 0:
            print(f"Epoch {epoch} | Batch {i} | RNN Loss: {loss_rnn.item():.4f} | LSTM Loss: {loss_lstm.item():.4f}")
            writer.add_scalar('Loss/RNN', loss_rnn.item(), epoch * len(dataloader) + i)
            writer.add_scalar('Loss/LSTM', loss_lstm.item(), epoch * len(dataloader) + i)
    
    avg_rnn_loss = rnn_loss_sum / num_batches
    avg_lstm_loss = lstm_loss_sum / num_batches
    torch.save({
        'epoch': epoch,
        'rnn_model_state_dict': rnn_model.state_dict(),
        'lstm_model_state_dict': lstm_model.state_dict(),
        'rnn_emb_state_dict': emb_rnn.state_dict(),
        'lstm_emb_state_dict': emb_lstm.state_dict(),
        'optimizer_rnn_state_dict': optimizer_rnn.state_dict(),
        'optimizer_lstm_state_dict': optimizer_lstm.state_dict(),
        'rnn_loss': loss_rnn.item(),
        'lstm_loss': loss_lstm.item(),
        'hyperparameters': {
            'dim_emb': dim_emb,
            'dim_h': dim_h,
            'lr': learning_rate,
            'batch_size': batch_size
        }
    }, f'4_LSTM_GRU/checkpoint/epoch_{epoch}.pt')

    # Keep only the last 3 checkpoints
    checkpoint_files = sorted(
        glob.glob(os.path.join('4_LSTM_GRU/checkpoint', 'epoch_*.pt')),
        key=lambda x: int(os.path.splitext(os.path.basename(x))[0].split('_')[1])
    )
    N_keep = 3
    if len(checkpoint_files) > N_keep:
        for ckpt in checkpoint_files[:-N_keep]:
            os.remove(ckpt)

    print(f"Saved checkpoint at epoch {epoch}")

letter_mappings = (lettre2id, id2lettre)

for begin_seq in ["The ", "We ", "My fellow Americans, ", "America ", "In conclusion, ", "About "]:
    print(f"Generating samples with beginning sequence: '{begin_seq}'")
    # Generate sample texts
    sample_lstm = generate(lstm_model, emb_lstm, eoscar, letter_mappings, start=begin_seq, maxlen=200)
    print(f"LSTM Sample:\n{sample_lstm}\n")

    sample_lstm_beam = generate_beam(lstm_model, emb_lstm, eoscar, letter_mappings, k=5, start=begin_seq, maxlen=200)
    print(f"LSTM Beam Search Sample:\n{sample_lstm_beam}\n")

    sample_lstm_nucleus = generate_beam_nucleus(lstm_model, emb_lstm, eoscar, letter_mappings, k=5, alpha=0.9, start=begin_seq, maxlen=200)
    print(f"LSTM Beam Nucleus Sampling Sample:\n{sample_lstm_nucleus}\n")
    print(f"Generating samples with beginning sequence: '{begin_seq}'")
    # Generate sample texts
    sample_lstm = generate(lstm_model, emb_lstm, eoscar, dic, start=begin_seq, maxlen=200)
    print(f"LSTM Sample:\n{sample_lstm}\n")

    sample_lstm_beam = generate_beam(lstm_model, emb_lstm, eoscar, dic, k=5, start=begin_seq, maxlen=200)
    print(f"LSTM Beam Search Sample:\n{sample_lstm_beam}\n")

    sample_lstm_nucleus = generate_beam_nucleus(lstm_model, emb_lstm, eoscar, dic, k=5, alpha=0.9, start=begin_seq, maxlen=200)
    print(f"LSTM Beam Nucleus Sampling Sample:\n{sample_lstm_nucleus}\n")
