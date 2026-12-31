"""The PFN: a transformer over one task's shots that returns a predictive for each candidate club.

Tokens are shots and candidate clubs. Context tokens (one per measured shot) attend to each other;
candidate tokens attend to the context and to themselves only, so candidates do not see each other
and the prediction for one candidate does not depend on which others are asked about. There is no
positional encoding: the context is a set. Padded context rows are invisible to every token.

Inputs are standardized inside the model (`Featurizer`), with means and sds estimated from prior
samples and stored with the weights, so a checkpoint takes raw SI task tensors. A candidate token
holds the same columns as the club part of a shot (tasks/encoding.py).

Output: logits (n, c, targets, bins) for one fresh shot with each candidate (`bars.Bars`).
"""

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from golfpfn.models.pfn import layout1, layout2
from golfpfn.sim.measurement import CHANNELS, STATES
from golfpfn.tasks.encoding import (
    CLUB_FEATURES,
    CONTEXT_FEATURES,
    DROPPED,
    HIDEABLE,
    ORDER,
    QUERY_FEATURES,
    SPEC_FIELDS,
    decode_clubs,
    decode_context,
)


@dataclass(frozen=True)
class PFNConfig:
    d_model: int = 256
    layers: int = 6
    heads: int = 8
    ff: int = 1024
    targets: int = 5
    bins: int = 128
    # Of the inputs. Networks from before Phase 8 have 1 (layout1.py), Phase 8's 2 (layout2.py), and
    # those of simulators v2 to v4 have 3, which lacks only the DROPPED columns.
    layout: int = 4


class Featurizer(nn.Module):
    """Raw task tensors -> standardized token features. Flags stay 0/1, and what is missing or
    unknown is zero after standardization too. A `layout` older than today's lacks some
    columns (PFNConfig.layout), and today's tensors lose them on the way in."""

    def __init__(self, layout: int = 4) -> None:
        super().__init__()
        self.layout = layout
        phase8 = layout == 2
        self.spec = layout2.SPEC if phase8 else len(SPEC_FIELDS)
        self.hide = layout2.HIDE if phase8 else len(HIDEABLE)
        self.tail = {2: 0, 3: len(ORDER), 4: len(ORDER) + len(DROPPED)}[layout]
        self.n_context = len(CONTEXT_FEATURES) - (0 if layout == 4 else len(DROPPED))
        if phase8:
            self.n_context = layout2.CONTEXT_SIZE
        self.n_query = layout2.QUERY_SIZE if phase8 else len(QUERY_FEATURES)
        self.register_buffer("mean", torch.zeros(self.n_context))
        self.register_buffer("sd", torch.ones(self.n_context))

    @torch.no_grad()
    def fit(self, context: torch.Tensor, context_mask: torch.Tensor, query: torch.Tensor) -> None:
        """Means and sds of specs, spec changes, readings and places in the session over the
        known, observed entries. Changes keep their zero: only their sd is used."""
        if self.layout != 4:
            raise ValueError("networks in an older input layout are not trained any more")
        d = decode_context(context[context_mask].double())
        q = decode_clubs(query.reshape(-1, query.shape[-1]).double())
        s, h, c = len(SPEC_FIELDS), len(HIDEABLE), len(CLUB_FEATURES)
        mean, sd = torch.zeros(self.n_context), torch.ones(self.n_context)

        def set_(j: int, v: torch.Tensor, centre: bool = True) -> None:
            if v.numel() > 1 and v.std() > 0:
                mean[j], sd[j] = v.mean() if centre else 0.0, v.std()

        spec, change, known, change_known = (
            torch.cat([d[k], q[k]]) for k in ("spec", "change", "known", "change_known")
        )
        for j in range(s - h):
            set_(j, spec[:, j])
        for j in range(h):
            set_(s - h + j, spec[known[:, j], s - h + j])
            set_(s + j, change[change_known[:, j], j], centre=False)
        for j in range(d["values"].shape[-1]):
            set_(c + j, d["values"][d["mask"][:, j], j])
        set_(self.n_context - self.tail, d["order"][d["order_known"]])
        at = CONTEXT_FEATURES.index("dropped_count")
        set_(at, d["dropped_count"][d["dropped_count_known"]], centre=False)
        self.mean.copy_(mean)
        self.sd.copy_(sd)

    def forward(self, context, context_mask, query):
        if self.layout == 2:
            context, query = layout2.convert(context, query)
        else:
            context = context[..., : self.n_context]
        s, h, n = self.spec, self.hide, len(CHANNELS)
        c = self.n_query
        flags = c + n + (len(STATES) - 1) * n  # where the reading states end

        def clubs(rows: torch.Tensor) -> torch.Tensor:
            x = (rows - self.mean[:c]) / self.sd[:c]
            known = rows[..., s + h : s + 2 * h]
            return torch.cat([x[..., : s - h], x[..., s - h : s] * known, x[..., s:]], -1)

        present = (context[..., c + n : flags].unflatten(-1, (-1, n)) > 0.5).any(-2)
        values = (context[..., c : c + n] - self.mean[c : c + n]) / self.sd[c : c + n]
        parts = [clubs(context[..., :c]), values * present, context[..., c + n : flags]]
        if self.tail:
            known = context[..., flags + 1 : flags + 2]
            order = (context[..., flags : flags + 1] - self.mean[flags]) / self.sd[flags]
            parts += [order * known, known, context[..., flags + 2 :] / self.sd[flags + 2 :]]
        return torch.cat(parts, -1) * context_mask[..., None], clubs(query)


class Layout1Featurizer(nn.Module):
    """The featurizer of networks trained before Phase 8, fed through `layout1.convert`."""

    def __init__(self) -> None:
        super().__init__()
        s = len(layout1.OLD_SPEC)
        self.n_context, self.n_query = layout1.CONTEXT_SIZE, 2 * s
        self.register_buffer("context_mean", torch.zeros(self.n_context))
        self.register_buffer("context_sd", torch.ones(self.n_context))
        self.register_buffer("spec_mean", torch.zeros(s))
        self.register_buffer("spec_sd", torch.ones(s))
        self.register_buffer("table", layout1.reference_specs().float(), persistent=False)

    def forward(self, context, context_mask, query):
        context, query = layout1.convert(context, context_mask, query, self.table)
        n_values = len(layout1.OLD_CHANNELS)
        observed = context[..., -n_values:]
        x = (context - self.context_mean) / self.context_sd
        values = x[..., -2 * n_values : -n_values] * observed
        x = torch.cat([x[..., : -2 * n_values], values, observed], -1) * context_mask[..., None]
        q = (query - self.spec_mean) / self.spec_sd
        dq = (query - query[:, :1]) / self.spec_sd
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
        if cfg.layout not in (1, 2, 3, 4):
            raise ValueError(f"unknown input layout {cfg.layout}")
        self.featurizer = Layout1Featurizer() if cfg.layout == 1 else Featurizer(cfg.layout)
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
