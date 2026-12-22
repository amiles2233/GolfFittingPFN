"""The PFN: a transformer over one task's shots that returns a predictive for each candidate club.

Tokens are shots and candidate clubs. Context tokens (one per measured shot) attend to each other;
candidate tokens attend to the context and to themselves only, so candidates do not see each other
and the prediction for one candidate does not depend on which others are asked about. There is no
positional encoding: the context is a set. Padded context rows are invisible to every token.

Inputs are standardized inside the model (`Featurizer`), with means and sds estimated from prior
samples and stored with the weights, so a checkpoint takes raw SI task tensors. A candidate token
holds its spec and its spec minus the spec of the first context shot (club A).

Output: logits (n, c, targets, bins) for one fresh shot with each candidate (`bars.Bars`).
"""

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from golfpfn.sim.measurement import MONITORS
from golfpfn.tasks.encoding import CONTEXT_FEATURES, QUERY_FEATURES, SPEC_FIELDS, decode_context


@dataclass(frozen=True)
class PFNConfig:
    d_model: int = 256
    layers: int = 6
    heads: int = 8
    ff: int = 1024
    targets: int = 5
    bins: int = 128


class Featurizer(nn.Module):
    """Raw task tensors -> standardized token features."""

    def __init__(self) -> None:
        super().__init__()
        s = len(SPEC_FIELDS)
        self.register_buffer("context_mean", torch.zeros(len(CONTEXT_FEATURES)))
        self.register_buffer("context_sd", torch.ones(len(CONTEXT_FEATURES)))
        self.register_buffer("spec_mean", torch.zeros(s))
        self.register_buffer("spec_sd", torch.ones(s))
        self.n_context = len(CONTEXT_FEATURES)
        self.n_query = len(QUERY_FEATURES) + s

    @torch.no_grad()
    def fit(self, context: torch.Tensor, context_mask: torch.Tensor, query: torch.Tensor) -> None:
        """Means and sds of context features over real, observed entries, and of specs."""
        rows = context[context_mask].double()
        d = decode_context(rows)
        s = len(SPEC_FIELDS)
        mean, sd = torch.zeros(rows.shape[-1]), torch.ones(rows.shape[-1])
        spec = torch.cat([d["spec"], query.reshape(-1, s).double()])
        mean[:s], sd[:s] = spec.mean(0), spec.std(0)
        m = len(MONITORS)  # monitor one-hot: left as is
        values, mask = d["values"], d["mask"]
        for j in range(values.shape[-1]):
            v = values[mask[:, j], j]
            if v.numel() > 1:
                mean[s + m + j], sd[s + m + j] = v.mean(), v.std()
        sd = torch.where(sd > 0, sd, torch.ones_like(sd))
        self.context_mean.copy_(mean)
        self.context_sd.copy_(sd)
        self.spec_mean.copy_(mean[:s])
        self.spec_sd.copy_(sd[:s])

    def forward(self, context, context_mask, query):
        s = len(SPEC_FIELDS)
        n_values = (len(CONTEXT_FEATURES) - s - len(MONITORS)) // 2
        observed = context[..., -n_values:]
        x = (context - self.context_mean) / self.context_sd
        # Missing readings are zero after standardization too; mask bits and monitor stay 0/1.
        values = x[..., -2 * n_values : -n_values] * observed
        x = torch.cat([x[..., : -2 * n_values], values, observed], -1) * context_mask[..., None]
        club_a = context[:, :1, :s]
        q = (query - self.spec_mean) / self.spec_sd
        dq = (query - club_a) / self.spec_sd
        return x, torch.cat([q, dq], dim=-1)


class Block(nn.Module):
    def __init__(self, cfg: PFNConfig) -> None:
        super().__init__()
        self.heads = cfg.heads
        self.norm1, self.norm2 = nn.LayerNorm(cfg.d_model), nn.LayerNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.ff = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.ff), nn.GELU(), nn.Linear(cfg.ff, cfg.d_model)
        )

    def forward(self, x: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        n, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(n, t, 3, self.heads, d // self.heads).unbind(2)
        q, k, v = (z.transpose(1, 2) for z in (q, k, v))
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed[:, None])
        x = x + self.proj(h.transpose(1, 2).reshape(n, t, d))
        return x + self.ff(self.norm2(x))


class PFN(nn.Module):
    def __init__(self, cfg: PFNConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.featurizer = Featurizer()
        self.context_in = nn.Linear(self.featurizer.n_context, cfg.d_model)
        self.query_in = nn.Linear(self.featurizer.n_query, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(cfg.d_model)
        self.out = nn.Linear(cfg.d_model, cfg.targets * cfg.bins)

    def forward(
        self, context: torch.Tensor, context_mask: torch.Tensor, query: torch.Tensor
    ) -> torch.Tensor:
        """context (n, k, CONTEXT_FEATURES), context_mask (n, k) bool, query (n, c,
        QUERY_FEATURES) -> logits (n, c, targets, bins)."""
        n, k = context_mask.shape
        c = query.shape[1]
        x, q = self.featurizer(context, context_mask, query)
        tokens = torch.cat([self.context_in(x), self.query_in(q)], dim=1)
        is_key = torch.cat([context_mask, torch.zeros(n, c, dtype=torch.bool,
                                                      device=context_mask.device)], 1)  # fmt: skip
        eye = torch.eye(k + c, dtype=torch.bool, device=context_mask.device)
        allowed = is_key[:, None, :] | eye  # every token sees the real context and itself
        allowed[:, :k, k:] = False  # context never sees candidates (they are only on the diagonal)
        allowed = allowed | eye
        for block in self.blocks:
            tokens = block(tokens, allowed)
        out = self.out(self.norm(tokens[:, k:]))
        return out.view(n, c, self.cfg.targets, self.cfg.bins)

    def config(self) -> dict:
        return asdict(self.cfg)
