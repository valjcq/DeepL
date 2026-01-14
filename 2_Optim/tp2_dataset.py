from sklearn.datasets import fetch_openml
from torch.utils.data import DataLoader, Dataset
import numpy as np


class MNISTDataset(Dataset):
    def __init__(self, path="./2_Optim/MNIST"):
        X, y = fetch_openml('mnist_784',
                            return_X_y=True,
                            as_frame=False,
                            data_home=path)
        self.X = X.astype('float32') / 255.0  # Normalize to [0, 1]
        self.y = y.astype('int64')

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

if __name__ == "__main__":
    # Example usage
    train_dataset = MNISTDataset()
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    # Affiche les 2 premiers exemples du premier batch
    for i, (x, y) in enumerate(train_loader):
        for img in x[:2]:
            img_2d = img.reshape(28, 28)
            # Simple ASCII visualization
            for row in img_2d:
                print("".join(['{:2}'.format('##' if pixel > 0.5 else '  ') for pixel in row]))
            print("\n" + "-"*28)
        print("y:", y[:2])
        break
