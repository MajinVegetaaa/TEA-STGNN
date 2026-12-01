"""Graph WaveNet (Wu et al., IJCAI 2019) with its graph as in the paper and official code (github.com/nnzhan/Graph-WaveNet).

Graph (as published): diffusion over the forward and backward transition matrices of the given graph,
P_f = A / rowsum(A) and P_b = A^T / rowsum(A^T), plus the self-adaptive adjacency A_adp = SoftMax(ReLU(E1 E2^T)) learned
from two node embeddings (dimension 10, as in the official code). Each graph convolution is
Z = W_0 X + sum over supports S in {P_f, P_b, A_adp} and k = 1..K of W_{S,k} S^k X, with K = 2, followed by dropout.

Adapted to yearly school snapshots in the same way as the Phase 5 fixed-support version (S7 baselines, DECISIONS
2026-12-01): 7 yearly steps, so two causal gated blocks with dilations 1 and 2 (receptive field 4 years) instead of
eight; batch normalisation replaced by layer normalisation per school and year, as in our MTGNN (schools appear and
disappear between years); the given graph is graph v2 (the target's relations combined), rebuilt each year from information before it.
The output at year t uses only years <= t (inputs at year t are history from earlier years), so it is the forecast for t.
"""
from __future__ import annotations

import torch
from torch import nn


class GWNWindow:
    """Inputs [years, schools, features] with the forward and backward transition matrices of each year."""

    def __init__(self, x, forward, backward):
        self.x, self.forward, self.backward = x, list(forward), list(backward)
        self.shape = x.shape

    def __getitem__(self, key):
        return GWNWindow(self.x[key], self.forward[key], self.backward[key])

    def to(self, device):
        return GWNWindow(self.x.to(device), [a.to(device) for a in self.forward], [a.to(device) for a in self.backward])


def transitions(snapshot, relations: list[str]):
    """(P_f, P_b) of one year's given graph: the relations' weights summed, row-normalised, as sparse CSR."""
    n = snapshot["campus"].x.shape[0]
    stores = [snapshot["campus", r, "campus"] for r in relations]
    index = torch.cat([s.edge_index for s in stores], 1)
    weight = torch.cat([s.edge_weight for s in stores]).float()
    out = []
    for src, dst in ((index[0], index[1]), (index[1], index[0])):      # A, then A^T
        degree = torch.zeros(n).index_add_(0, src, weight).clamp_min(1e-12)
        a = torch.sparse_coo_tensor(torch.stack([src, dst]), weight / degree[src], (n, n)).coalesce()
        out.append(a.to_sparse_csr())
    return out[0], out[1]


def prepare(snapshots, relations: list[str]) -> GWNWindow:
    forward, backward = zip(*[transitions(s, relations) for s in snapshots])
    return GWNWindow(torch.stack([s["campus"].x for s in snapshots]), forward, backward)


class GraphWaveNetPaper(nn.Module):
    def __init__(self, features: int, hidden: int, outputs: int, nodes: int, dropout: float = 0.0,
                 embedding: int = 10, order: int = 2, dilations=(1, 2)):
        super().__init__()
        self.order, self.dilations = order, dilations
        self.e1 = nn.Parameter(torch.randn(nodes, embedding))      # official code: randn node vectors
        self.e2 = nn.Parameter(torch.randn(embedding, nodes))
        self.start = nn.Linear(features, hidden)
        self.filters = nn.ModuleList(nn.Linear(2 * hidden, hidden) for _ in dilations)
        self.gates = nn.ModuleList(nn.Linear(2 * hidden, hidden) for _ in dilations)
        self.skips = nn.ModuleList(nn.Linear(hidden, hidden) for _ in dilations)
        self.gconv = nn.ModuleList(nn.Linear((1 + 3 * order) * hidden, hidden) for _ in dilations)
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in dilations)
        self.dropout = nn.Dropout(dropout)
        self.end = nn.Sequential(nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, outputs))

    def adaptive(self) -> torch.Tensor:
        return torch.softmax(torch.relu(self.e1 @ self.e2), dim=1)

    def forward(self, window: GWNWindow) -> torch.Tensor:
        h = self.start(window.x)
        adp = self.adaptive()
        skip = 0
        for i, d in enumerate(self.dilations):
            residual = h
            delayed = torch.cat((torch.zeros_like(h[:d]), h[:-d]), 0)        # causal: x_t and x_{t-d}
            pair = torch.cat((h, delayed), -1)
            h = torch.tanh(self.filters[i](pair)) * torch.sigmoid(self.gates[i](pair))
            skip = skip + self.skips[i](h)
            years = []
            for t in range(h.shape[0]):
                parts = [h[t]]
                for support in (window.forward[t], window.backward[t], adp):
                    z = h[t]
                    for _ in range(self.order):
                        z = support @ z
                        parts.append(z)
                years.append(torch.cat(parts, -1))
            h = self.dropout(self.gconv[i](torch.stack(years)))
            h = self.norms[i](h + residual)
        return self.end(skip + h)
