from utils import random_walk, construct_graph, TripletDataset
import math
from tqdm import tqdm
import networkx as nx
from torch import nn
from torch.utils.data import DataLoader
import random
import torch
from torch.utils.tensorboard import SummaryWriter

import time
import logging


logging.basicConfig(level=logging.INFO)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


##  TODO: 

if __name__=="__main__":
    PATH = "data/ml-32m/"
    logging.info("Constructing graph")
    movies_graph, movies = construct_graph(PATH + "movies.csv", PATH + "ratings.csv", size_limit=10000)
    logging.info("Sampling walks")
    walks = random_walk(movies_graph, 5, 10, 1, 1)
    nodes2id = dict(zip(movies_graph.nodes(), range(len(movies_graph.nodes()))))
    id2nodes = list(movies_graph.nodes())
    id2title = [movies[movies.movieId==idx].iloc[0].title for idx in id2nodes]
    walks = [[nodes2id[node] for node in walk] for walk in walks]
    
    logging.info("Number of nodes in the graph: {}".format(len(movies_graph.nodes())))
    logging.info("Number of edges in the graph: {}".format(len(movies_graph.edges())))
    logging.info("Example of movies titles:")
    for i in range(10):
        logging.info("- {}".format(id2title[i]))
    # Construire le dataset triplet

    dataset = TripletDataset(walks, window_size=2, num_negative=5)
    dataloader = DataLoader(dataset, batch_size=128, shuffle=True, num_workers=4)

    # Entrainer avec une triplet loss
    embedding_dim = 64
    model = nn.Embedding(len(movies_graph.nodes()), embedding_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.TripletMarginLoss(margin=1.0, p=2)

    writer = SummaryWriter(log_dir="runs/gnn_experiment_1")

    num_epochs = 5
    global_step = 0
    logging.info("Starting training")
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        start_time = time.time()
        for batch in tqdm(dataloader):
            anchor, positive, negatives = batch
            anchor = anchor.to(device)
            positive = positive.to(device)
            negatives = negatives.to(device)

            optimizer.zero_grad()
            anchor_emb = model(anchor)
            positive_emb = model(positive)
            loss = 0.0
            for neg in negatives.t():
                negative_emb = model(neg)
                loss += criterion(anchor_emb, positive_emb, negative_emb)
            loss /= negatives.size(1)

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            writer.add_scalar("Loss/train", loss.item(), global_step)
            global_step += 1

        avg_epoch_loss = epoch_loss / len(dataloader)
        elapsed_time = time.time() - start_time
        logging.info(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_epoch_loss:.4f}, Time: {elapsed_time:.2f}s")

        logging.info("Logging embeddings to TensorBoard")

        model.eval()
        with torch.no_grad():
            embeddings = model.weight.detach().cpu()   # (N, D)
            metadata = id2title
            writer.add_embedding(
                mat=embeddings,
                metadata=metadata,
                global_step=global_step,
                tag="Movie_embeddings"
            )

            logging.info("Embedding visualization saved")

    logging.info("Training completed")
