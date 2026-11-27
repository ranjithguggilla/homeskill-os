"""Fixed held-out scenario seeds. Training never uses seeds from these ranges."""

from __future__ import annotations

SUITES: dict[str, dict] = {
    "smoke": {
        "seeds": list(range(900_000, 900_003)),
        "tier": "S0",
        "description": "three nominal episodes for CI",
    },
    "diagnostic": {
        "seeds": list(range(2_000_000, 2_000_005)),
        "tier": "S1",
        "description": "five nominal episodes for checkpoint diagnostics",
    },
    "nominal": {
        "seeds": list(range(1_000_000, 1_000_030)),
        "tier": "S1",
        "description": "30 nominal Humanoid-v5 episodes, default reset noise",
    },
}


def suite_seeds(name: str) -> list[int]:
    if name not in SUITES:
        raise KeyError(f"unknown suite {name!r}; choose from {sorted(SUITES)}")
    return list(SUITES[name]["seeds"])


def suite_tier(name: str) -> str:
    return SUITES[name]["tier"]
