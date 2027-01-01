import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(3)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)


class TCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Conv1d(16, 16, 3, dilation=d) for d in [1, 2, 4, 8])
        self.head = nn.Linear(16, 1)

    def forward(self, x, w, arm):
        n, t, k, f = x.shape
        assert arm == "C"
        z = (x * w[..., None]).sum(2).transpose(1, 2).contiguous()
        for conv in self.layers:
            z = F.relu(conv(F.pad(z, (2 * conv.dilation[0], 0))))
        z = z.transpose(1, 2)
        return self.head(z).squeeze(-1)
