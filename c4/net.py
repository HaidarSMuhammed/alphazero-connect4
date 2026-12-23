"""Policy-value residual network and its NumPy evaluator."""
import numpy as np
import torch
from torch import nn

from . import game


class Block(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.a = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU())
        self.b = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch))

    def forward(self, x):
        return torch.relu(x + self.b(self.a(x)))


class Net(nn.Module):
    def __init__(self, ch=48, blocks=4):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(3, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(),
                                  *[Block(ch) for _ in range(blocks)])
        self.policy = nn.Sequential(nn.Conv2d(ch, 16, 1), nn.ReLU(), nn.Flatten(), nn.Linear(16 * 42, 7))
        self.value = nn.Sequential(nn.Conv2d(ch, 8, 1), nn.ReLU(), nn.Flatten(), nn.Linear(8 * 42, 64),
                                   nn.ReLU(), nn.Linear(64, 1), nn.Tanh())

    def forward(self, x):
        h = self.body(x)
        return self.policy(h), self.value(h).squeeze(1)


def evaluator(model):
    model.eval()

    @torch.inference_mode()
    def evaluate(pos, mask):
        logits, value = model(torch.from_numpy(game.to_planes(pos, mask)))
        logits = logits.masked_fill(~torch.from_numpy(game.legal_moves(mask)), float("-inf"))
        return logits.softmax(1).numpy(), value.numpy().astype(np.float32)

    return evaluate
