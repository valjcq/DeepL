import math
import torch
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import seaborn as sns
sns.set()

from utils import PositionalEncoding


def plot_positional_encoding_similarity(d_model: int, max_len: int):
    """Affiche la similarité des token en fonction de leur position
    """
    positions = torch.arange(0, max_len).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2) *
                         -(math.log(10000.0) / d_model))
    pe_matrix = torch.zeros(max_len, d_model)
    pe_matrix[:, 0::2] = torch.sin(positions * div_term)
    pe_matrix[:, 1::2] = torch.cos(positions * div_term)

    similarity = torch.matmul(pe_matrix, pe_matrix.T)

    plt.figure(figsize=(10, 8))
    sns.heatmap(similarity.numpy(), cmap='viridis')
    plt.title('Positional Encoding Similarity')
    plt.xlabel('Position')
    plt.ylabel('Position')
    plt.show()
    return similarity


if __name__ == "__main__":
    plot_positional_encoding_similarity(d_model=16, max_len=100)