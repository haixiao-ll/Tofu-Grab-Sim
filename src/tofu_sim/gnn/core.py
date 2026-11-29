# -*- coding: utf-8 -*-
"""iCANN 约束的豆腐 GNN 代理模型。"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def build_edges(tets: np.ndarray):
    es = set()
    for t in tets:
        for a in range(4):
            for b in range(a + 1, 4):
                i, j = int(t[a]), int(t[b])
                es.add((min(i, j), max(i, j)))
    e = np.asarray(sorted(es), dtype=np.int64)
    return np.stack([e[:, 0], e[:, 1]], axis=0), e


class GNNForce(nn.Module):
    def __init__(self, node_in=7, edge_in=7, hidden=96, layers=3):
        super().__init__()
        self.enc = nn.Linear(node_in, hidden)
        self.msg = nn.Sequential(nn.Linear(2 * hidden + edge_in, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.upd = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.out = nn.Linear(hidden, 3)
        self.layers = layers

    def forward(self, h, edge_index, eattr):
        h = self.enc(h)
        src, dst = edge_index
        for _ in range(self.layers):
            m = self.msg(torch.cat([h[src], h[dst], eattr], dim=-1))
            agg = torch.zeros_like(h).index_add_(0, dst, m)
            h = h + self.upd(torch.cat([h, agg], dim=-1))
        return self.out(h)
