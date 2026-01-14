import math
import torch
from tqdm import tqdm
import pandas as pd
from collections import defaultdict
from itertools import combinations
import networkx as nx
import random


def construct_graph(movies_fn, ratings_fn, min_rating=5, min_weight=10, size_limit: int | None =1000):
    """ Construit le graphe des films:
    * movies_fn : movies.csv
    * ratings_fn : ratings.csv
    * min_rating : seuil minimal du score pour lier un utilisateur à un film
    * min_weight : seuil minimal du poids d'une arête pour la garder dans le graphe
    * size_limit : nombre maximal de noeuds dans le graphe (None pour illimité)
    """
    movies = pd.read_csv(movies_fn)
    ratings = pd.read_csv(ratings_fn)

    rated_movies = ratings[ratings.rating >= min_rating]
    grouped_movies = rated_movies[['userId', 'movieId']].groupby('userId').agg(list)
    pair_freq = defaultdict(int)
    item_freq = defaultdict(int)

    for lst_movies in tqdm(grouped_movies['movieId']):
        pairs = combinations(sorted(lst_movies), 2)
        for i in lst_movies:
            item_freq[i] += 1
        for (i, j) in pairs:
            pair_freq[(i, j)] += 1

    # Limiter la taille du graphe si size_limit est spécifié
    if size_limit is not None:
        # Garder les size_limit films les plus fréquents
        top_items = set(sorted(item_freq, key=item_freq.get, reverse=True)[:size_limit])
        # Filtrer pair_freq et item_freq
        pair_freq = {k: v for k, v in pair_freq.items() if k[0] in top_items and k[1] in top_items}
        item_freq = {k: v for k, v in item_freq.items() if k in top_items}
    else:
        top_items = set(item_freq.keys())

    movies_graph = nx.Graph()
    log_total = math.log(sum(item_freq.values()))
    # Pointwise Mutual Information : pmi(x,y) = log p(x,y)/(p(x)p(y)) = log (p(x,y)) - log(p(x)) -log(p(y))
    for (i, j), f in pair_freq.items():
        pmi = f * (math.log(f) - math.log(item_freq[i]) - math.log(item_freq[j]) + log_total)
        if pmi >= min_weight:
            movies_graph.add_edge(i, j, weight=pmi)

    # Garder uniquement les noeuds dans top_items
    movies_graph = movies_graph.subgraph(top_items).copy()

    return movies_graph, movies


def random_walk(graph, num_walks=5, num_steps=10, p=1, q=1):
    """"
        Construit un ensemble de chemins dans le graphe par marche aléatoire biaisée :
        * graph : graphe
        * num_walks: nombre de chemins par noeud
        * num_step : longueur des chemins
        * p : plus p est grand, plus l'exploration est incitée, p  petit -> plus il y a des retours en arriere
        * q : plus q est grand, plus la marche reste localisée, q petit -> s'écarte des noeuds explorés
    """
    def next_step(previous, current):
        def get_pq(n):
            if n == current:
                return p
            if graph.has_edge(n, previous):
                return 1
            return q
        weights = [w['weight']/get_pq(n) for n, w in graph[current].items()]
        return random.choices(list(graph[current]), weights=weights)[0]
    walks = []
    nodes = list(graph.nodes())
    for walk_iter in range((num_walks)):
        for node in tqdm(nodes):
            walk = [node]
            cur_node = node
            prev_node = None
            for step  in range(num_steps):
                next_node = next_step(prev_node,cur_node)
                walk.append(next_node)
                prev_node = cur_node
                cur_node = next_node
            walks.append(walk)
    return walks


class TripletDataset:
    """
    Dataset de triplets pour entrainer un modèle de représentation de noeuds par apprentissage
    par contraste.
    """
    def __init__(self, walks, window_size=2, num_negative=5):
        self.samples = []
        self.window_size = window_size
        self.num_negative = num_negative
        self.node_set = set()
        for walk in walks:
            walk_length = len(walk)
            for i, node in enumerate(walk):
                self.node_set.add(node)
                start = max(0, i - window_size)
                end = min(walk_length, i + window_size + 1)
                for j in range(start, end):
                    if i != j:
                        self.samples.append((node, walk[j]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        anchor, positive = self.samples[idx]
        negatives = random.choices(list(self.node_set - {anchor, positive}), k=self.num_negative)
        negatives = torch.tensor(negatives, dtype=torch.long)
        anchor = torch.tensor(anchor, dtype=torch.long)
        positive = torch.tensor(positive, dtype=torch.long)
        return anchor, positive, negatives