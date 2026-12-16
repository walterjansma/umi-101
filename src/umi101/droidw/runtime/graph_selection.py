"""Exact edge-selection acceleration; no changes to which edges are kept.

An empty removal is a true no-op. For a nonempty removal, materialize integer
indices once instead of repeating CUDA boolean nonzero across every buffer.
"""

import torch


def oldest_removal(age, incoming_count, maximum):
    ages = age.detach().cpu()
    remove_count = min(len(ages), max(0, len(ages) + incoming_count - maximum))
    remove = torch.zeros(len(ages), dtype=torch.bool)
    remove[torch.argsort(ages, descending=True, stable=True)[:remove_count]] = True
    return remove


def remove_factors(self, mask, store=False):
    selected = mask.detach().to(device="cpu", dtype=torch.bool)
    drop_cpu = torch.nonzero(selected, as_tuple=False).flatten()
    if not drop_cpu.numel():
        return
    keep = torch.nonzero(~selected, as_tuple=False).flatten().to(self.device)
    drop = drop_cpu.to(self.device)
    if store:
        self.ii_inac = torch.cat((self.ii_inac, self.ii[drop]), 0)
        self.jj_inac = torch.cat((self.jj_inac, self.jj[drop]), 0)
        self.target_inac = torch.cat((self.target_inac, self.target[:, drop]), 1)
        self.weight_inac = torch.cat((self.weight_inac, self.weight[:, drop]), 1)
    self.ii = self.ii[keep]
    self.jj = self.jj[keep]
    self.age = self.age[keep]
    if self.corr_impl == "volume":
        self.corr = self.corr[keep]
    if self.net is not None:
        self.net = self.net[:, keep]
    if self.inp is not None:
        self.inp = self.inp[:, keep]
    self.target = self.target[:, keep]
    self.weight = self.weight[:, keep]


def filter_repeated(self, ii, jj):
    if not ii.numel() or not (self.ii.numel() or self.ii_inac.numel()):
        return ii, jj
    existing_count = self.ii.numel() + self.ii_inac.numel()
    pairs = (
        torch.stack(
            (torch.cat((self.ii, self.ii_inac, ii)), torch.cat((self.jj, self.jj_inac, jj)))
        )
        .cpu()
        .tolist()
    )
    existing = set(zip(pairs[0][:existing_count], pairs[1][:existing_count], strict=True))
    keep = [
        index
        for index, pair in enumerate(
            zip(pairs[0][existing_count:], pairs[1][existing_count:], strict=True)
        )
        if pair not in existing
    ]
    # Preserve duplicate candidates: original removes only previously stored
    # edges, not duplicate pairs within this incoming list.
    if len(keep) == ii.numel():
        return ii, jj
    indices = torch.tensor(keep, dtype=torch.long, device=ii.device)
    return ii[indices], jj[indices]


def install(graph_type, *, deduplicate=False):
    graph_type.rm_factors = remove_factors
    if deduplicate:
        graph_type._FactorGraph__filter_repeated_edges = filter_repeated
