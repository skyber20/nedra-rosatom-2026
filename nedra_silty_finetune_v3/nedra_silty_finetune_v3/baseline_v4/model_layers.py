"""Last-layer classifier operating in the same normalized feature space as the reference bank."""
import torch.nn.functional as F
from torch import nn


class NormalizedLinear(nn.Linear):
    def forward(self, inputs):
        normalized = F.normalize(inputs.float(), dim=-1)
        return F.linear(normalized, self.weight.float(), self.bias.float())
