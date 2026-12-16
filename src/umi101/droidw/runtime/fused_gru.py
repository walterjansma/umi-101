"""Combine independent GRU gates sharing inputs; no learned parameter changes."""

import torch
from torch import nn


def concat_convs(modules):
    first = modules[0]
    merged = nn.Conv2d(
        first.in_channels,
        sum(m.out_channels for m in modules),
        first.kernel_size,
        stride=first.stride,
        padding=first.padding,
        device=first.weight.device,
        dtype=first.weight.dtype,
    )
    with torch.no_grad():
        merged.weight.copy_(torch.cat([m.weight for m in modules]))
        merged.bias.copy_(torch.cat([m.bias for m in modules]))
    return merged


class FusedGRU(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.convzr = concat_convs([original.convz, original.convr])
        self.convglo = concat_convs([original.convz_glo, original.convr_glo, original.convq_glo])
        self.w = original.w
        self.convq = original.convq

    def forward(self, net, *inputs):
        inp = torch.cat(inputs, dim=1)
        net_inp = torch.cat([net, inp], dim=1)
        glo = (torch.sigmoid(self.w(net)) * net).mean(dim=(2, 3), keepdim=True)
        z_glo, r_glo, q_glo = self.convglo(glo).chunk(3, dim=1)
        z, r = self.convzr(net_inp).chunk(2, dim=1)
        z = torch.sigmoid(z + z_glo)
        r = torch.sigmoid(r + r_glo)
        q = torch.tanh(self.convq(torch.cat([r * net, inp], dim=1)) + q_glo)
        return (1 - z) * net + z * q
