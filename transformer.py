"""The `sequence` finder learning: a small Transformer (SASRec style) made with PyTorch. About 10 minutes on this laptop's CPU.

At many moments in each person's list it must guess the favourites in the next 15 movies, from everything before that moment.
Method: W.-C. Kang and J. McAuley, "Self-Attentive Sequential Recommendation", 2018.
"""
import math
import time
import zlib
from pathlib import Path

import numpy as np

from reader import HEADS, LAST, pauses

SIZE, LAYERS, FORGET = 64, 2, 0.25                             # numbers per movie, Transformer blocks, dropout
AHEAD, EPOCHS, BATCH, SHARE, SPEED = 15, 20, 3000, 0.25, 2e-3
FOLDER = Path(__file__).parent / "work"                        # every learned Transformer is kept here, so a second run is quick


def network(movies):
    import torch
    from torch import nn
    import torch.nn.functional as F

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.n1, self.n2 = nn.LayerNorm(SIZE), nn.LayerNorm(SIZE)
            self.qkv, self.out = nn.Linear(SIZE, 3 * SIZE), nn.Linear(SIZE, SIZE)
            self.f1, self.f2 = nn.Linear(SIZE, 4 * SIZE), nn.Linear(4 * SIZE, SIZE)
            self.drop = nn.Dropout(FORGET)

        def forward(self, x):
            people, n, _ = x.shape
            q, k, v = (z.view(people, n, HEADS, SIZE // HEADS).transpose(1, 2) for z in self.qkv(self.n1(x)).chunk(3, -1))
            looked = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(people, n, SIZE)
            x = x + self.drop(self.out(looked))
            return x + self.drop(self.f2(F.gelu(self.f1(self.n2(x)), approximate="tanh")))

    class Reader(nn.Module):
        def __init__(self):
            super().__init__()
            self.item, self.rate = nn.Embedding(movies, SIZE), nn.Embedding(6, SIZE)
            self.gap, self.pos = nn.Embedding(6, SIZE), nn.Embedding(LAST, SIZE)
            for e in (self.item, self.rate, self.gap, self.pos):
                nn.init.normal_(e.weight, std=0.02)
            self.bias = nn.Parameter(torch.zeros(movies))
            self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
            self.norm, self.drop = nn.LayerNorm(SIZE), nn.Dropout(FORGET)

        def forward(self, movie, rating, pause):
            x = self.item(movie) * math.sqrt(SIZE) + self.rate(rating) + self.pos.weight[:movie.shape[1]] + self.gap(pause)
            x = self.drop(x)
            for block in self.blocks:
                x = block(x)
            return self.norm(x)

    return Reader()


def pieces(first, end, random):
    """Cuts every list into pieces of at most 150 movies, at a new random place each time, and puts similar lengths in one batch."""
    count = end - first
    offset = np.where(count > LAST, random.integers(1, LAST + 1, len(count)), LAST)
    who = np.flatnonzero(count)
    start, stop, starts, stops = first[who], np.minimum(first[who] + offset[who], end[who]), [], []
    while len(who):
        starts.append(start)
        stops.append(stop)
        more = stop < end[who]
        who, start = who[more], stop[more]
        stop = np.minimum(start + LAST, end[who])
    start, stop = np.concatenate(starts), np.concatenate(stops)
    long_enough = stop - start >= 2
    start, stop = start[long_enough], stop[long_enough]
    order = np.argsort(stop - start + random.random(len(start)) * 8)
    start, stop = start[order], stop[order]
    length, batches, a = stop - start, [], 0
    while a < len(start):
        b = min(len(start), a + max(1, BATCH // length[a]))
        while (b - a) * length[b - 1] > BATCH * 1.15 and b - a > 1:
            b -= max(1, (b - a) // 20)
        batches.append((a, b))
        a = b
    return start, stop, batches


def learn(known, name, log=print):
    """Returns the weights as NumPy arrays. If this Transformer was already learned from the same ratings, it is only read from the disk."""
    data = zlib.crc32(b"".join(x.astype(np.int64).tobytes() for x in (known.user, known.movie, known.rating, known.seconds)))
    file = FOLDER / f"transformer_{name}.npz"
    if file.exists():
        with np.load(file) as saved:
            if int(saved["data"]) == data:
                return {k: saved[k] for k in saved.files if k != "data"}
    import torch
    import torch.nn.functional as F
    torch.manual_seed(0)
    torch.set_num_threads(4)
    random, net = np.random.default_rng(0), network(known.movies)
    user, movie, rating, seconds = known.user, known.movie, known.rating.astype(np.int64), known.seconds
    count, rows = np.bincount(user, minlength=known.people), len(user)
    end, pause = np.cumsum(count), pauses(user, seconds)
    brake = [p for p in net.parameters() if p.ndim > 1]
    optimizer = torch.optim.AdamW([{"params": brake, "weight_decay": 0.02},
                                   {"params": [p for p in net.parameters() if p.ndim < 2], "weight_decay": 0.0}], lr=SPEED, betas=(0.9, 0.98))
    place = np.full((known.people, known.movies), 2 ** 31 - 1, np.int32)           # where in the list each movie was rated
    step, steps, start_time = 0, None, time.time()
    for epoch in range(1, EPOCHS + 1):
        net.train()
        order = np.lexsort((random.random(rows), seconds, user))                   # a new random order inside the same second
        m, r = movie[order], rating[order]
        place[user, m] = np.arange(rows, dtype=np.int32)
        start, stop, batches = pieces(end - count, end, random)
        steps, total, seen = steps or len(batches) * EPOCHS, 0.0, 0
        for i in random.permutation(len(batches)):
            a, b = batches[i]
            row = start[a:b, None] + np.arange((stop - start)[b - 1])
            real = row < stop[a:b, None]
            row = np.where(real, row, 0)
            moments = real & (random.random(real.shape) < SHARE)                   # a quarter of the moments become questions
            at = row[moments]
            if not len(at):
                continue
            following = at[:, None] + np.arange(1, AHEAD + 1)
            favourite = following < end[user[at]][:, None]
            following = np.where(favourite, following, 0)
            favourite &= r[following] >= 4
            useful = favourite.any(axis=1)
            moments[moments] = useful
            at, following, favourite = at[useful], following[useful], favourite[useful]
            if not len(at):
                continue
            speed = SPEED * min(1, (step + 1) / 200) * (0.5 + 0.5 * math.cos(math.pi * min(step / steps, 1)))
            for group in optimizer.param_groups:
                group["lr"] = speed + 1e-6
            state = net(*(torch.from_numpy(np.where(real, x[row], 0)) for x in (m, r, pause)))[torch.from_numpy(moments)]
            score = state @ net.item.weight.T + net.bias
            score = score.masked_fill(torch.from_numpy(place[user[at]] <= at[:, None].astype(np.int32)), -1e9)       # already rated
            chance, wanted = F.log_softmax(score, 1), torch.from_numpy(favourite.astype(np.float32))
            loss = (-(chance.gather(1, torch.from_numpy(m[following])) * wanted).sum(1) / wanted.sum(1)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            step, total, seen = step + 1, total + loss.item() * len(at), seen + len(at)
        log(f"  Transformer {name}, round {epoch} of {EPOCHS}: loss {total / seen:.4f}, {time.time() - start_time:.0f} s", flush=True)
    weights = {k: v.detach().numpy().copy() for k, v in net.state_dict().items()}
    FOLDER.mkdir(exist_ok=True)
    np.savez(file, data=data, **weights)
    return weights
