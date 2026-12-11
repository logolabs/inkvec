"""Several answers and a judge, instead of one averaged answer.

A hidden stretch often has more than one believable completion (a long border under a cover
hides a thin strip, or a large shape). A network trained to give one answer under a distance
loss gives the average of them, which is neither. Here the completer gives K answers and only
the one closest to the truth is trained on each example (multiple choice learning, Guzman-Rivera
et al. 2012; for deep networks Lee et al. 2016 and Rupprecht et al. 2017, whose relaxed form is
used: the winner takes nearly all of the gradient and the rest share a little, so no answer
dies; with a share of 0.1 the four answers drifted back into one within 20 minutes). A small
judge reads the middle of the network and is trained to say which answer wins (the scoring
head of Letzelter et al. 2023). All four from memory, not re-checked.

At use the network returns the judge's choice; `mode` can be set to an answer's number to get
that one, so that the best of K (what a perfect judge would reach) can be measured.
"""

from __future__ import annotations

import math
import os

import torch

import train_outline_flow as FL

ANSWERS = 4
SHARE = float(os.environ.get("MANY_SHARE", 0.02))    # what the answers that did not win get of the gradient, together
APART = float(os.environ.get("MANY_APART", 0.02))    # how far apart the extra answers start


class ManyNet(FL.FlowNet):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        width, middle = self.stem.out_features, self.merge.out_features
        self.more = torch.nn.Linear(width, 2 * self.patch * (ANSWERS - 1))      # answer 0 is the old head
        self.judge = torch.nn.Sequential(torch.nn.Linear(middle, middle), torch.nn.GELU(), torch.nn.Linear(middle, ANSWERS))
        torch.nn.init.normal_(self.more.weight, std=APART)                       # the answers must start apart
        torch.nn.init.zeros_(self.more.bias)
        self.mode = "judge"

    def spread(self):
        """After the old weights are loaded: every extra answer starts as the old one, nudged."""
        with torch.no_grad():
            self.more.weight.add_(self.head.weight.repeat(ANSWERS - 1, 1))
            self.more.bias.add_(self.head.bias.repeat(ANSWERS - 1))

    def forward(self, x, picture=None, where=None, on=None, infill=True):
        batch, _, points = x.shape
        moment = x[:, -1, 0].float()
        rates = torch.exp(-math.log(1000.0) * torch.arange(64, device=x.device) / 64)
        angle = moment[:, None] * 1000.0 * rates[None]
        code = self.time(torch.cat([angle.sin(), angle.cos()], dim=1).to(x.dtype))
        y = self.stem(x.transpose(1, 2).reshape(batch, points // self.patch, -1)) + self.time_outer(code)[:, None]
        outer = self.turn(y.shape[1], y.shape[2], x.device)
        for layer in self.down_layers:
            y = layer(y, outer)
        skip = y
        y = self.merge(y.reshape(batch, y.shape[1] // self.patch, -1)) + self.time_middle(code)[:, None]
        inner = self.turn(y.shape[1], y.shape[2], x.device)
        for layer in self.middle:
            y = layer(y, inner)
        votes = self.judge(y.mean(1)).float()                                    # [B, ANSWERS]
        y = self.join(torch.cat([self.split(y).reshape(batch, skip.shape[1], -1), skip], dim=2)) + self.time_up(code)[:, None]
        for layer in self.up_layers:
            y = layer(y, outer)
        every = torch.cat([self.head(y), self.more(y)], dim=2)                   # [B, positions, ANSWERS * patch * 2]
        every = every.reshape(batch, -1, ANSWERS, self.patch, 2).permute(0, 2, 4, 1, 3).reshape(batch, ANSWERS, 2, points)
        if self.training:
            return votes, every
        pick = votes.argmax(1) if self.mode == "judge" else torch.full((batch,), int(self.mode), device=x.device)
        return votes, every[torch.arange(batch, device=x.device), pick]


def loss_of(votes, every, guess, target, on, bend_weight):
    """Relaxed winner-takes-all over the answers, and the judge's loss. Returns (loss, the
    winner's distance term for the log, share of wins per answer)."""
    import torch.nn.functional as F

    predicted = guess[:, None] + every.float().transpose(2, 3) * on[:, None, :, None]          # [B, K, N, 2]
    count = on.sum(1).clamp_min(1)[:, None]
    each = (F.smooth_l1_loss(predicted, target[:, None].expand_as(predicted), beta=0.01, reduction="none").sum(3) * on[:, None]).sum(2) / count
    if bend_weight:
        bend = lambda loop: (torch.roll(loop, -1, -2) - 2 * loop + torch.roll(loop, 1, -2)) * 128.0
        near = (on.float() + torch.roll(on, 1, 1).float() + torch.roll(on, -1, 1).float()).clamp(max=1)[:, None]
        bent = (F.smooth_l1_loss(bend(predicted), bend(target)[:, None].expand_as(predicted), beta=0.01, reduction="none").sum(3) * near).sum(2) / near.sum(2).clamp_min(1)
        each = each + bend_weight * bent
    winner = each.argmin(1)
    best = each.gather(1, winner[:, None])[:, 0]
    loss = ((1 - SHARE) * best + SHARE * each.mean(1)).mean() + 0.1 * F.cross_entropy(votes, winner)
    wins = torch.bincount(winner, minlength=ANSWERS).float() / len(winner)
    size = (every.float().abs() * on[:, None, None, :]).sum((2, 3)) / on.sum(1).clamp_min(1)[:, None]      # how far each answer moves off the straight join
    gap = (each.amax(1) - best).mean()
    loss_of.seen = {"moved": [round(float(v), 4) for v in size.mean(0)], "best": round(float(best.mean()), 4),
                    "worst_minus_best": round(float(gap), 4), "truth_moved": round(float(((target - guess).abs().sum(2) * on).sum(1).div(on.sum(1).clamp_min(1)).mean()), 4)}
    return loss, best.mean(), wins, (votes.argmax(1) == winner).float().mean()


CHOICES = 3                   # the model's answer, the straight join, the shape left as it is


class JudgeNet(FL.FlowNet):
    """One answer, and a judge of three ways to complete: the model's answer, the straight
    join, or the visible shape left as it is (the outline then runs along the cover's edge).

    Winner-takes-all answers did not form here: started from the trained completer, an extra
    answer is either a noisy copy that never wins or, with a larger share of the gradient, a
    second copy of the average. But three different completions already exist at no cost, and
    on real logos the best of the three per shape scores 0.82 against the model's 0.79 (0.957
    against 0.904 on shapes 5 to 10 % hidden). What was missing is the judge; a linear one over
    eleven hand-made numbers, fitted on a few hundred shapes, did not find it. This one reads
    the network's own middle and is trained on every example."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        middle = self.merge.out_features
        self.judge = torch.nn.Sequential(torch.nn.Linear(middle, middle), torch.nn.GELU(), torch.nn.Linear(middle, CHOICES))

    def forward(self, x, picture=None, where=None, on=None, infill=True):
        batch, _, points = x.shape
        moment = x[:, -1, 0].float()
        rates = torch.exp(-math.log(1000.0) * torch.arange(64, device=x.device) / 64)
        angle = moment[:, None] * 1000.0 * rates[None]
        code = self.time(torch.cat([angle.sin(), angle.cos()], dim=1).to(x.dtype))
        y = self.stem(x.transpose(1, 2).reshape(batch, points // self.patch, -1)) + self.time_outer(code)[:, None]
        outer = self.turn(y.shape[1], y.shape[2], x.device)
        for layer in self.down_layers:
            y = layer(y, outer)
        skip = y
        y = self.merge(y.reshape(batch, y.shape[1] // self.patch, -1)) + self.time_middle(code)[:, None]
        inner = self.turn(y.shape[1], y.shape[2], x.device)
        for layer in self.middle:
            y = layer(y, inner)
        votes = self.judge(y.mean(1)).float()
        y = self.join(torch.cat([self.split(y).reshape(batch, skip.shape[1], -1), skip], dim=2)) + self.time_up(code)[:, None]
        for layer in self.up_layers:
            y = layer(y, outer)
        return votes, self.head(y).reshape(batch, points, 2).transpose(1, 2)


def choices(predicted, guess, seen, on):
    """The three completions [B, 3, N, 2] in the completer's frame: the model's, the straight
    join (`guess`, the chord), the shape as it is seen (`seen`, the visible loop)."""
    return torch.stack([predicted, guess, torch.where(on[..., None], seen, guess)], 1)


def judge_loss(votes, predicted, guess, seen, target, on, margin=0.02):
    """The judge learns which of the three completions overlaps the true shape most. The
    model's answer keeps the label unless another beats it by `margin` of overlap, so that the
    judge leaves the model alone when it does not matter."""
    import torch.nn.functional as F

    import train_outline1d as T

    with torch.no_grad():
        three = choices(predicted.detach(), guess, seen, on)
        overlap = torch.stack([T.loop_overlap(three[:, k], target) for k in range(CHOICES)], 1)
        overlap[:, 0] += margin
        label = overlap.argmax(1)
    return F.cross_entropy(votes, label), torch.bincount(label, minlength=CHOICES).float() / len(label), (votes.argmax(1) == label).float().mean()
