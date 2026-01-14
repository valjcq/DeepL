from textloader import  string2code, id2lettre
import math
import torch.nn.functional as F
import torch
import numpy

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def generate(rnn, emb, eos, dic, start="", maxlen=200, decoder=None):
    """
    Generate text from the RNN.
    If a decoder is provided, it will be used to decode the RNN output for backward compatibility.
    """
    lettre2id, id2lettre = dic
    device = next(rnn.parameters()).device
    rnn.eval()  # Set to evaluation mode

    # Initialize sequence
    if start == "":
        sequence = [0]  # Start with null token
        generated = ""
    else:
        sequence = [lettre2id.get(c, 0) for c in start]
        generated = start

    with torch.no_grad():  # No gradients needed for generation
        for _ in range(maxlen):
            # Convert sequence to tensor
            x = torch.tensor([sequence], dtype=torch.long, device=device)

            # Get embeddings and forward pass
            x_emb = emb(x)
            rnn_output = rnn(x_emb)
            if decoder is not None:
                logits = decoder(rnn_output)
            else:
                logits = rnn_output  # Assume logits are returned directly

            # Sample from the last position
            probs = F.softmax(logits[0, -1, :], dim=-1)
            next_token_id = torch.multinomial(probs, num_samples=1).item()

            if next_token_id == eos:
                break

            # Append to sequence
            sequence.append(next_token_id)
            next_char = id2lettre[next_token_id]
            generated += next_char

    rnn.train()  # Set back to training mode
    return generated


def generate_beam(rnn, emb, eos, dic, k, start="", maxlen=200):
    """
        Génère une séquence en beam-search : à chaque itération, on explore pour chaque candidat les k symboles les plus probables; puis seuls les k meilleurs candidats de l'ensemble des séquences générées sont conservés (au sens de la vraisemblance) pour l'itération suivante.
        * rnn : le réseau
        * emb : la couche d'embedding
        * decoder : le décodeur
        * eos : ID du token end of sequence
        * k : le paramètre du beam-search
        * start : début de la phrase
        * maxlen : longueur maximale
    """
    lettre2id, id2lettre = dic
    device = next(rnn.parameters()).device
    rnn.eval()  # Set to evaluation mode
    
    # Initialize beam with the start sequence
    if start == "":
        initial_sequence = [0]  # Start with null token
    else:
        initial_sequence = [lettre2id.get(c, 0) for c in start]
    
    beam = [(initial_sequence, 0.0)]  # List of (sequence, log_prob)
    
    with torch.no_grad():  # No gradients needed for generation
        for _ in range(maxlen):
            all_candidates = []
            for seq, log_prob in beam:
                x = torch.tensor([seq], dtype=torch.long, device=device)
                x_emb = emb(x)
                logits = rnn(x_emb)
                probs = F.softmax(logits[0, -1, :], dim=-1)
                
                # Get top k candidates
                topk_probs, topk_indices = torch.topk(probs, k)
                
                for i in range(k):
                    next_token_id = topk_indices[i].item()
                    candidate_seq = seq + [next_token_id]
                    candidate_log_prob = log_prob + torch.log(topk_probs[i]).item()
                    all_candidates.append((candidate_seq, candidate_log_prob))
            
            # Select top k sequences from all candidates
            all_candidates.sort(key=lambda x: x[1], reverse=True)
            beam = all_candidates[:k]
            
            # Check for EOS in beam
            if any(seq[-1] == eos for seq, _ in beam):
                break
    
    # Select the best sequence from the beam
    best_sequence, _ = max(beam, key=lambda x: x[1])
    
    # Convert to string
    generated = ''.join([id2lettre[token_id] for token_id in best_sequence if token_id != eos])
    
    rnn.train()  # Set back to training mode
    return generated


# Nucleus sampling with beam search
def generate_beam_nucleus(rnn, emb, eos, dic, k, alpha=0.9, start="", maxlen=200):
    lettre2id, id2lettre = dic
    device = next(rnn.parameters()).device
    rnn.eval()
    
    if start == "":
        initial_sequence = [0]
    else:
        initial_sequence = [lettre2id.get(c, 0) for c in start]
    
    beam = [(initial_sequence, 0.0)]
    completed = []
    
    with torch.no_grad():
        for step in range(maxlen):
            
            all_candidates = []
            
            for seq, log_prob in beam:
                # Si séquence terminée, la garder
                if seq[-1] == eos:
                    completed.append((seq, log_prob))
                    continue
                
                # Si séquence trop longue, forcer l'arrêt
                if len(seq) >= maxlen:  # ← Sécurité supplémentaire
                    completed.append((seq, log_prob))
                    continue
                
                x = torch.tensor([seq], dtype=torch.long, device=device)
                x_emb = emb(x)
                logits = rnn(x_emb)
                logits_last = logits[0, -1, :]
                
                probs = F.softmax(logits_last, dim=-1)
                sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                cumsum_probs = torch.cumsum(sorted_probs, dim=0)
                nucleus_mask = cumsum_probs <= alpha
                nucleus_mask[0] = True
                
                nucleus_indices = sorted_indices[nucleus_mask]
                nucleus_probs = sorted_probs[nucleus_mask]
                nucleus_probs = nucleus_probs / nucleus_probs.sum()
                
                    candidate_log_prob = log_prob + math.log(next_prob)
                sampled_idx = torch.multinomial(nucleus_probs, num_samples, replacement=False)
                
                for idx in sampled_idx:
                    next_token_id = nucleus_indices[idx].item()
                    next_prob = nucleus_probs[idx].item()
                    candidate_seq = seq + [next_token_id]
                    candidate_log_prob = log_prob + torch.log(torch.tensor(next_prob)).item()
                    all_candidates.append((candidate_seq, candidate_log_prob))
            
            if not all_candidates:  # Tous terminés
                break
            
            all_candidates.sort(key=lambda x: x[1], reverse=True)
            beam = all_candidates[:k]
            
            # Si tous les beams sont terminés, arrêter
            if all(seq[-1] == eos for seq, _ in beam):
                completed.extend(beam)
                break
    
    all_sequences = completed + beam
    if all_sequences:
        best_sequence, _ = max(all_sequences, key=lambda x: x[1])
    else:
        best_sequence = initial_sequence
    
    generated = ''.join([id2lettre[token_id] for token_id in best_sequence 
                        if token_id != eos and token_id != 0])
    
    rnn.train()
    return generated
