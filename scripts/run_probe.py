"""
ToneBench v0.1
Run K-means tone probing experiment.
"""

import torch
from torch.utils.data import DataLoader
from tonebench.probing.dataset import KMeansToneDataset
from tonebench.probing.models import LSTMToneProbe

def main():
    # TODO: replace with your real paths
    feature_paths = ["path/to/features.npy"]
    label_paths = ["path/to/labels.npy"]

    dataset = KMeansToneDataset(feature_paths, label_paths)
    loader = DataLoader(dataset, batch_size=16, shuffle=True, collate_fn=collate)

    model = LSTMToneProbe(
        vocab_size=200,    # K
        num_classes=5
    )

    print(f"Loaded {len(dataset)} samples")
    print("ToneBench K-means probe ready.")

def collate(batch):
    xs, ys = zip(*batch)
    lengths = torch.tensor([len(x) for x in xs])
    xs = torch.nn.utils.rnn.pad_sequence(xs, batch_first=True)
    ys = torch.tensor(ys)
    return xs, lengths, ys

if __name__ == "__main__":
    main()
