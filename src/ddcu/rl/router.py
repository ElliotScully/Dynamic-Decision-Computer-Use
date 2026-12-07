"""S5 router: p(reason) from the decide readout, trained by policy gradient.

Inputs are the decide readout's last hidden state (the "Answer:" position) and the
S4 gate features (`ddcu.gate.features.state_features`). The router's logit is a
fixed prior plus a small MLP whose output layer starts at zero, so an untrained
router *is* its prior:

- with an S4 gate (`gate.json`), the prior is the gate's logit shifted by its
  threshold, so p(reason) >= 0.5 exactly where the S4 GatePolicy escalates;
- without one, the prior is a constant `logit(init_reason_prob)`.

The router is a few hundred thousand parameters and lives on the CPU; it never
backpropagates into the backbone (its inputs come from no-grad rollouts).
"""

from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from ddcu.gate.features import FEATURE_NAMES, state_features
from ddcu.gate.model import Gate
from ddcu.model.decide import Readout
from ddcu.types import Observation


def router_inputs(readout: Readout, obs: Observation) -> tuple[torch.Tensor, torch.Tensor]:
    """(hidden state, raw gate features in FEATURE_NAMES order) for one decide readout."""
    if readout.hidden is None:
        raise ValueError("the router needs the readout's hidden state (with_hidden=True)")
    features = state_features(readout.logits, readout.choices, obs)
    return readout.hidden.float(), torch.tensor([features[name] for name in FEATURE_NAMES])


class Router(nn.Module):
    def __init__(self, hidden_size: int, mlp_dim: int = 64, gate: Gate | None = None,
                 init_reason_prob: float = 0.1):
        super().__init__()
        self.config = {"hidden_size": hidden_size, "mlp_dim": mlp_dim,
                       "gate": asdict(gate) if gate else None, "init_reason_prob": init_reason_prob}
        self.norm = nn.LayerNorm(hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size + len(FEATURE_NAMES), mlp_dim), nn.GELU(), nn.Linear(mlp_dim, 1)
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

        # Prior logit = features @ prior_w + prior_b (a constant when there is no gate).
        prior_w = torch.zeros(len(FEATURE_NAMES))
        prior_b = math.log(init_reason_prob / (1 - init_reason_prob))
        if gate is not None:
            for name, mean, std, weight in zip(gate.feature_names, gate.mean, gate.std, gate.weights):
                prior_w[FEATURE_NAMES.index(name)] = weight / std
            prior_b = (gate.bias - sum(w * m / s for w, m, s in zip(gate.weights, gate.mean, gate.std))
                       - math.log(gate.threshold / (1 - gate.threshold)))
        self.register_buffer("prior_w", prior_w)
        self.register_buffer("prior_b", torch.tensor(float(prior_b)))

    def forward(self, hidden: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """Logit of p(reason); hidden (..., H), features (..., F) raw."""
        prior = features @ self.prior_w + self.prior_b
        # Counts and logit margins are unbounded; log1p keeps every feature O(1).
        x = torch.cat([self.norm(hidden), torch.log1p(features.clamp(min=0))], dim=-1)
        return prior + self.mlp(x).squeeze(-1)

    @torch.no_grad()
    def reason_prob(self, readout: Readout, obs: Observation) -> float:
        return float(torch.sigmoid(self(*router_inputs(readout, obs))))

    def save(self, path: Path) -> None:
        torch.save({"config": self.config, "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path: Path) -> Router:
        data = torch.load(path, map_location="cpu", weights_only=True)
        config = dict(data["config"])
        gate = config.pop("gate")
        router = cls(**config, gate=Gate(**gate) if gate else None)
        router.load_state_dict(data["state_dict"])
        return router.eval()
