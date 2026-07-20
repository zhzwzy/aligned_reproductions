"""Three-layer spatial graph convolutional network -- paper Section III.C.

Graph nodes are the L=19 landmarks. Each node feature is the flattened
spatialized feature of size M x 256 x 3 (levels x channels x 3-vector). The
layer update rule is eq (5):

    F <- phi( F W1 + A F W2 )

where A in R^{LxL} is a learnable connectivity matrix initialized to 1/L, W1
extracts high-level node representations, and A F W2 aggregates information from
neighbors. phi is ReLU. A dropout of 0.25 is applied after each of the first two
layers; the last layer has NO activation because the regressed 2-D displacement
can be positive or negative.

Node-feature dimensions across the three layers (paper Section III.C):
    M*256*3 (=4608 for M=6) -> 512 -> 128 -> 2
"""

import torch
import torch.nn as nn


class GraphConv(nn.Module):
    """One spatial graph-conv layer: phi(F W1 + A F W2), eq (5).

    W1 acts on the node's own feature; W2 acts on the neighbor-aggregated
    feature A F. A is a learnable (num_landmarks x num_landmarks) matrix,
    initialized to 1/num_landmarks per the paper.
    """

    def __init__(self, in_features, out_features, num_landmarks=19,
                 dropout=0.25, activation=True):
        super().__init__()
        self.w1 = nn.Linear(in_features, out_features)   # F W1  (self term)
        self.w2 = nn.Linear(in_features, out_features)   # A F W2 (neighbor term)
        self.A = nn.Parameter(torch.ones(num_landmarks, num_landmarks) / float(num_landmarks))
        self.activation = nn.ReLU(inplace=True) if activation else None
        self.drop = nn.Dropout(p=dropout) if (activation and dropout > 0) else None
        nn.init.orthogonal_(self.w1.weight)
        nn.init.zeros_(self.w1.bias)
        nn.init.orthogonal_(self.w2.weight)
        nn.init.zeros_(self.w2.bias)

    def forward(self, F_nodes):
        # F_nodes: (B, L, in_features)
        B = F_nodes.size(0)
        A_hat = self.A.unsqueeze(0).expand(B, -1, -1)            # (B, L, L)
        neighbor = torch.bmm(A_hat, F_nodes)                     # A F
        out = self.w1(F_nodes) + self.w2(neighbor)              # F W1 + A F W2
        if self.activation is not None:
            out = self.activation(out)
            if self.drop is not None:
                out = self.drop(out)
        return out


class GCNHead(nn.Module):
    """Three stacked GraphConv layers decoding node features to 2-D offsets.

    in_features -> 512 -> 128 -> 2, dropout 0.25 after the first two layers,
    no activation on the last (paper Section III.C).
    """

    def __init__(self, in_features, num_landmarks=19, dropout=0.25):
        super().__init__()
        self.gc1 = GraphConv(in_features, 512, num_landmarks, dropout, activation=True)
        self.gc2 = GraphConv(512, 128, num_landmarks, dropout, activation=True)
        self.gc3 = GraphConv(128, 2, num_landmarks, dropout=0.0, activation=False)

    def forward(self, F_nodes):
        x = self.gc1(F_nodes)
        x = self.gc2(x)
        x = self.gc3(x)
        return x                                                # (B, L, 2)
