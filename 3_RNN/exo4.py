import torch
import torch.nn as nn
import torch.nn.functional as F
import string, unicodedata, sys, random
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from utils import RNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------------------------------------------
# === Dataset utils ===
# ------------------------------------------------------------
LETTRES = string.ascii_letters + string.punctuation + string.digits + ' '
id2lettre = dict(zip(range(1, len(LETTRES) + 1), LETTRES))
id2lettre[0] = ''  # NULL CHARACTER
lettre2id = {v: k for k, v in id2lettre.items()}
VOCAB_SIZE = len(LETTRES) + 1

def normalize(s):
    return ''.join(c for c in unicodedata.normalize('NFD', s) if c in LETTRES)

def string2code(s):
    return torch.tensor([lettre2id[c] for c in normalize(s)])

def code2string(t):
    if type(t) != list:
        t = t.tolist()
    return ''.join(id2lettre[i] for i in t)

class TrumpDataset(Dataset):
    def __init__(self, text, maxsent=None, maxlen=None):
        maxlen = maxlen or sys.maxsize
        full_text = normalize(text)
        self.phrases = [p[:maxlen].strip() + "." for p in full_text.split(".") if len(p) > 0]
        if maxsent is not None:
            self.phrases = self.phrases[:maxsent]
        self.MAX_LEN = max([len(p) for p in self.phrases])

    def __len__(self):
        return len(self.phrases)

    def __getitem__(self, i):
        t = string2code(self.phrases[i])
        t = torch.cat([torch.zeros(self.MAX_LEN - t.size(0), dtype=torch.long), t])
        return t[:-1], t[1:]  # input seq, target seq

# ------------------------------------------------------------
# === Training ===
# ------------------------------------------------------------
PATH = "./data/"
BATCH_SIZE = 64
HIDDEN_SIZE = 1024
EMB_SIZE = 256
LEARNING_RATE = 1e-3
EPOCHS = 20

data_trump = DataLoader(
    TrumpDataset(open(PATH + "trump_full_speech.txt", "rb").read().decode(), maxlen=200),
    batch_size=BATCH_SIZE, shuffle=True
)

embedding_model = nn.Embedding(VOCAB_SIZE, EMB_SIZE).to(device)
model = RNN(dim_x=EMB_SIZE, dim_h=HIDDEN_SIZE, batch_size=BATCH_SIZE).to(device)
decoder_model = nn.Linear(HIDDEN_SIZE, VOCAB_SIZE).to(device)

optimizer = torch.optim.Adam(list(model.parameters()) +
                             list(embedding_model.parameters()) +
                             list(decoder_model.parameters()), lr=LEARNING_RATE)
criterion = nn.CrossEntropyLoss()
writer = SummaryWriter()

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    print(f"Starting epoch {epoch+1}/{EPOCHS}...")
    for i, (inputs, targets) in enumerate(data_trump):
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        embedded = embedding_model(inputs)
        hidden = model.forward(embedded, return_sequences=True)
        logits = decoder_model(hidden)
        loss = criterion(logits.view(-1, VOCAB_SIZE), targets.view(-1))
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(data_trump)
    writer.add_scalar('Loss/train', avg_loss, epoch)
    print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {avg_loss:.4f}")

# ------------------------------------------------------------
# === Text generation ===
# ------------------------------------------------------------
def generate_text(model, embedding_model, decoder_model, start_seq, length=200, temperature=0.7):
    model.eval()
    embedding_model.eval()
    decoder_model.eval()
    
    input_seq = string2code(start_seq).unsqueeze(1).to(device)  # [seq_len, 1]

    print("=== DEBUG STEP 1 ===")
    print("input_seq:", input_seq.shape)  # [seq_len, 1]
    print("input_seq (ids):", input_seq.squeeze().tolist())
    embedded = embedding_model(input_seq)
    print("embedded:", embedded.shape)  # [seq_len, 1, emb_size]
    print("embedded[0]:", embedded[0])

    embedded = embedding_model(input_seq)  # [seq_len, 1, emb_size]
    hidden = model.forward(embedded, return_sequences=False)  # [1, hidden_size]
    hidden = model.forward(embedded, return_sequences=False)
    print("=== DEBUG STEP 2 ===")
    print("hidden:", hidden.shape)
    print("hidden[0,:5]:", hidden[0,:5])  # voir quelques valeurs

    generated_seq = start_seq
    input_char = input_seq[-1].unsqueeze(0)  # [1, 1]

    for _ in range(length):
        input_char = input_seq[-1].unsqueeze(0)
        embedded_char = embedding_model(input_char)
        print("=== DEBUG STEP 3 ===")
        print("embedded_char:", embedded_char.shape)  # [1, 1, emb_size]
        print("embedded_char[0,0,:5]:", embedded_char[0,0,:5])

        hidden = model.one_step(embedded_char.squeeze(1), hidden)
        print("hidden after one_step:", hidden.shape)
        print("hidden[0,:5]:", hidden[0,:5])

        logits = decoder_model(hidden)
        print("logits:", logits.shape)
        print("logits[0,:10]:", logits[0,:10])
        probs = F.softmax(logits / 0.7, dim=-1)
        print("probs[0,:10]:", probs[0,:10])
        print("sum probs:", probs.sum())
        next_char_id = torch.multinomial(probs, 1).item()
        print("next_char_id:", next_char_id, "char:", id2lettre[next_char_id])
        generated_seq += id2lettre[next_char_id]
        input_char[0,0] = next_char_id
        print("updated input_char:", input_char)
        break


    return generated_seq


# Example of text generation
start_sequence = ["My fellow Americans", " We will make", " The future of", " Together we", " Our country will"]
generated_text = [generate_text(model, embedding_model, decoder_model, seq, length=200) for seq in start_sequence]
print("Generated Text:\n", "\n".join(generated_text))