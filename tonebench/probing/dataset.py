import numpy as np
import torch
from torch.utils.data import Dataset

class KMeansToneDataset(Dataset):
    """
    Dataset for tone probing from K-means discrete units.

    Each item:
      - x: LongTensor of shape (T,)
      - y: int tone label
    """

    def __init__(self, feature_paths, label_paths):
        self.features = []
        self.labels = []

        for fpath, lpath in zip(feature_paths, label_paths):
            feats = np.load(fpath, allow_pickle=True)
            labels = np.load(lpath, allow_pickle=True)

            for x, y in zip(feats, labels):
                self.features.append(torch.LongTensor(x))
                self.labels.append(int(y))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]
