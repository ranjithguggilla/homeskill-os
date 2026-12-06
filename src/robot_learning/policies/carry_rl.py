"""Learning on HomeCarry: PPO (with or without a tracking reward), BC, BC then PPO, DAgger.

Every variant shares the network, the observation normaliser, the curriculum, the env split
(frozen low level, learned arms) and the budget in environment steps. Each run writes:

* ``runs/<id>/telemetry.jsonl``: one row per update (PPO) or iteration (DAgger) with env
  steps, wall time, stage, per-stage rolling success, episode counts, reward-term means and
  optimiser statistics;
* ``runs/<id>/episodes.jsonl``: one row per finished training episode (stage, success,
  failure, terms);
* ``runs/<id>/tb/``: the same scalars as TensorBoard events (read back with tbparse);
* ``runs/<id>/ckpt_<steps>.pt`` every ``ckpt_every`` steps and ``final.pt``;
* ``runs/<id>/run.json``: config, config hash, code hash, seed, versions, hardware, costs.

Curriculum (decided before the runs): stages in ``CURRICULUM`` order. A stage is promoted
when the rolling success of its last 20 episodes reaches 0.5 (earned), or when the run passes
the stage's share of the budget (forced; shares 0.15 / 0.15 / 0.10 / 0.15, the rest is the full
task). After the first promotion 25% of episodes rehearse an earlier stage, chosen uniformly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from ..envs.carry_learn import ARMS, CURRICULUM, OBS_DIM, CarryLearnEnv

FORCED_SHARE = (0.15, 0.15, 0.10, 0.15)
PROMOTE_SUCCESS = 0.5
PROMOTE_WINDOW = 20
REHEARSAL = 0.25


# --- network -----------------------------------------------------------------------------


class Normalizer:
    """Running mean and variance of observations (frozen at evaluation)."""

    def __init__(self, dim: int):
        self.mean = np.zeros(dim)
        self.var = np.ones(dim)
        self.count = 1e-4

    def update(self, x: np.ndarray) -> None:
        x = np.atleast_2d(x)
        bm, bv, bn = x.mean(0), x.var(0), len(x)
        delta = bm - self.mean
        tot = self.count + bn
        self.mean = self.mean + delta * bn / tot
        m2 = self.var * self.count + bv * bn + delta**2 * self.count * bn / tot
        self.var = m2 / tot
        self.count = tot

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10, 10)

    def state(self) -> dict:
        return {"mean": self.mean.tolist(), "var": self.var.tolist(), "count": self.count}

    def load(self, st: dict) -> None:
        self.mean = np.array(st["mean"])
        self.var = np.array(st["var"])
        self.count = st["count"]


def mlp(i: int, o: int, h: int = 256) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, o))


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, log_std: float = -0.5):
        super().__init__()
        self.actor = mlp(obs_dim, act_dim)
        self.critic = mlp(obs_dim, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), log_std))

    def dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(self.actor(obs), self.log_std.exp())

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)


PREV_ACTION = slice(OBS_DIM - len(ARMS), OBS_DIM)  # the last 14 observation values


def mask_prev(obs: np.ndarray) -> np.ndarray:
    """Zero the previous-action block (the BC ablation that removes the copycat shortcut)."""
    obs = np.array(obs, dtype=np.float32, copy=True)
    obs[..., PREV_ACTION] = 0.0
    return obs


class Policy:
    """Deterministic evaluation wrapper: ``policy(obs) -> action`` (mean, clipped)."""

    def __init__(self, net: ActorCritic, norm: Normalizer, mask_prev_action: bool = False):
        self.net, self.norm, self.mask_prev_action = net, norm, mask_prev_action

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if self.mask_prev_action:
            obs = mask_prev(obs)
        with torch.no_grad():
            x = torch.as_tensor(self.norm(obs), dtype=torch.float32)
            return np.clip(self.net.actor(x).numpy(), -1, 1)

    def save(self, path: Path, extra: dict | None = None) -> None:
        extra = {**(extra or {}), "mask_prev_action": self.mask_prev_action}
        torch.save({"net": self.net.state_dict(), "norm": self.norm.state(), "extra": extra}, path)

    @staticmethod
    def load(path: Path) -> Policy:
        ck = torch.load(path, weights_only=False)
        act_dim = ck["net"]["log_std"].shape[0]
        net = ActorCritic(OBS_DIM, act_dim)
        net.load_state_dict(ck["net"])
        norm = Normalizer(OBS_DIM)
        norm.load(ck["norm"])
        return Policy(net, norm, bool(ck.get("extra", {}).get("mask_prev_action", False)))


# --- curriculum ---------------------------------------------------------------------------


class Curriculum:
    def __init__(self, budget: int, stages=CURRICULUM):
        self.stages = list(stages)
        self.idx = 0
        self.budget = budget
        self.recent: dict[str, deque] = {s: deque(maxlen=PROMOTE_WINDOW) for s in self.stages}
        self.promotions: list[dict] = []
        bounds, acc = [], 0.0
        for s in FORCED_SHARE[: len(self.stages) - 1]:
            acc += s
            bounds.append(acc)
        self.bounds = bounds

    @property
    def current(self) -> str:
        return self.stages[self.idx]

    def sample(self, rng: np.random.Generator) -> str:
        if self.idx > 0 and rng.random() < REHEARSAL:
            return self.stages[int(rng.integers(self.idx))]
        return self.current

    def record(self, stage: str, success: bool, steps: int) -> None:
        self.recent[stage].append(bool(success))
        self.maybe_promote(steps)

    def rate(self, stage: str) -> float | None:
        r = self.recent[stage]
        return float(np.mean(r)) if r else None

    def maybe_promote(self, steps: int) -> None:
        if self.idx >= len(self.stages) - 1:
            return
        r = self.recent[self.current]
        earned = len(r) >= PROMOTE_WINDOW and np.mean(r) >= PROMOTE_SUCCESS
        forced = steps >= self.bounds[self.idx] * self.budget
        if earned or forced:
            self.promotions.append(
                {"from": self.current, "steps": steps, "how": "earned" if earned else "forced"}
            )
            self.idx += 1


# --- provenance ---------------------------------------------------------------------------


def code_hash() -> str:
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for f in sorted(root.rglob("*.py")):
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def versions() -> dict:
    import gymnasium
    import mujoco

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "mujoco": mujoco.__version__,
        "gymnasium": gymnasium.__version__,
        "numpy": np.__version__,
    }


def hardware() -> str:
    return f"{platform.machine()} {os.cpu_count()} cores {platform.system()}"


class Tracker:
    """JSONL plus TensorBoard writer for one run."""

    def __init__(self, run_dir: Path):
        from torch.utils.tensorboard import SummaryWriter

        self.dir = run_dir
        self.tele = (run_dir / "telemetry.jsonl").open("a")
        self.eps = (run_dir / "episodes.jsonl").open("a")
        self.tb = SummaryWriter(str(run_dir / "tb"))

    def episode(self, row: dict) -> None:
        self.eps.write(json.dumps(row) + "\n")

    def update(self, row: dict) -> None:
        self.tele.write(json.dumps(row) + "\n")
        self.tele.flush()
        self.eps.flush()
        step = row["env_steps"]
        for k, v in row.items():
            if isinstance(v, (int, float)) and v is not None and k != "env_steps":
                self.tb.add_scalar(k, v, step)

    def close(self) -> None:
        self.tele.close()
        self.eps.close()
        self.tb.close()


# --- PPO ----------------------------------------------------------------------------------


def make_env(cfg: dict, seed: int, seeds: list[int], human_refs=None) -> CarryLearnEnv:
    return CarryLearnEnv(
        stage=CURRICULUM[0],
        seeds=seeds,
        assist_cap=cfg.get("assist_cap", 0.25),
        tracking=cfg.get("tracking"),
        human_refs=human_refs,
        leg_residual=cfg.get("leg_residual", 0.0),
        rng_seed=seed,
    )


def train_ppo(
    cfg: dict,
    seed: int,
    run_dir: Path,
    init: Path | None = None,
    session_budget_s: float | None = None,
) -> dict:
    """PPO with GAE, clipped objective and a KL-adaptive learning rate (step three's rule).

    With ``session_budget_s`` the run stops at the first rollout boundary past the budget,
    saves everything it needs in ``state.pt`` and resumes from there on the next call (for
    machines whose shell calls are time-limited). The episode in progress at a pause is
    dropped; its steps still count against the budget.
    """
    from .carry_data import train_seeds
    from .references import load_human_refs

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    budget = int(cfg["budget_steps"])
    seeds = train_seeds()
    human = load_human_refs() if cfg.get("tracking") == "human" else None
    env = make_env(cfg, seed, seeds, human)
    act_dim = env.n_act
    net = ActorCritic(OBS_DIM, act_dim, cfg.get("log_std", -0.5))
    norm = Normalizer(OBS_DIM)
    if init is not None:
        bc = torch.load(init, weights_only=False)
        sd = bc["net"]
        own = net.state_dict()
        for k, v in sd.items():
            if k.startswith("actor.") and k in own:
                if own[k].shape == v.shape:
                    own[k] = v
                elif k in ("actor.4.weight", "actor.4.bias"):
                    # arms from BC; the leg residual rows start at zero
                    own[k][: v.shape[0]] = v
                    own[k][v.shape[0] :] = 0
        own["log_std"] = torch.full((act_dim,), cfg.get("log_std", -0.5))
        net.load_state_dict(own)
        norm.load(bc["norm"])
    opt = torch.optim.Adam(net.parameters(), lr=cfg.get("lr", 3e-4))
    lr = cfg.get("lr", 3e-4)
    cur = Curriculum(budget)
    tr = Tracker(run_dir)
    n_roll = cfg.get("rollout", 4096)
    gamma, lam, clip = cfg.get("gamma", 0.99), cfg.get("lambda", 0.95), 0.2
    epochs, mb = cfg.get("epochs", 5), cfg.get("minibatch", 512)
    target_kl = cfg.get("target_kl", 0.02)
    critic_warmup = cfg.get("critic_warmup_updates", 0)
    cap_schedule = cfg.get("cap_schedule")  # [start_cap, end_cap, from_fraction]
    ckpt_every = cfg.get("ckpt_every", 50_000)
    next_ckpt = ckpt_every
    steps = 0
    wall0 = time.perf_counter()
    stage = cur.sample(rng)
    obs, _ = env.reset(options={"stage": stage})
    ep_terms: dict[str, list] = defaultdict(list)
    ep_count = defaultdict(int)
    update = 0
    wall_prev = 0.0
    sessions = 1
    state_path = run_dir / "state.pt"
    if state_path.exists():
        st = torch.load(state_path, weights_only=False)
        net.load_state_dict(st["net"])
        opt.load_state_dict(st["opt"])
        norm.load(st["norm"])
        cur, rng = st["cur"], st["rng"]
        torch.set_rng_state(st["torch_rng"])
        env.np_random_local = st["env_rng"]
        env.assist_cap = st["assist_cap"]
        steps, update, lr = st["steps"], st["update"], st["lr"]
        next_ckpt, wall_prev = st["next_ckpt"], st["wall"]
        ep_count = defaultdict(int, st["ep_count"])
        sessions = st["sessions"] + 1
        stage = cur.sample(rng)
        obs, _ = env.reset(options={"stage": stage})
    while steps < budget:
        if session_budget_s is not None and time.perf_counter() - wall0 > session_budget_s:
            torch.save(
                {
                    "net": net.state_dict(),
                    "opt": opt.state_dict(),
                    "norm": norm.state(),
                    "cur": cur,
                    "rng": rng,
                    "torch_rng": torch.get_rng_state(),
                    "env_rng": env.np_random_local,
                    "assist_cap": env.assist_cap,
                    "steps": steps,
                    "update": update,
                    "lr": lr,
                    "next_ckpt": next_ckpt,
                    "wall": wall_prev + time.perf_counter() - wall0,
                    "ep_count": dict(ep_count),
                    "sessions": sessions,
                },
                state_path,
            )
            tr.close()
            return {"paused": True, "env_steps": steps}
        buf_o, buf_a, buf_lp, buf_r, buf_v, buf_d, buf_tv = [], [], [], [], [], [], []
        for _ in range(n_roll):
            norm.update(obs)
            x = torch.as_tensor(norm(obs), dtype=torch.float32)
            with torch.no_grad():
                dist = net.dist(x)
                a = dist.sample()
                lp = dist.log_prob(a).sum()
                v = net.value(x)
            o2, r, term, trunc, info = env.step(a.numpy())
            steps += 1
            buf_o.append(norm(obs))
            buf_a.append(a.numpy())
            buf_lp.append(float(lp))
            buf_r.append(r)
            buf_v.append(float(v))
            buf_d.append(float(term))
            boot = 0.0
            if trunc and not term:
                with torch.no_grad():
                    boot = float(net.value(torch.as_tensor(norm(o2), dtype=torch.float32)))
            buf_tv.append((trunc or term, boot))
            obs = o2
            if term or trunc:
                s = info["episode_summary"]
                cur.record(s["stage"], s["success"], steps)
                ep_count[s["stage"]] += 1
                for k, v2 in s["terms"].items():
                    ep_terms[f"{s['stage']}/{k}"].append(v2 / max(s["steps"], 1))
                tr.episode({"env_steps": steps, **s})
                if cap_schedule:
                    c0, c1, f0 = cap_schedule
                    frac = steps / budget
                    env.assist_cap = (
                        c0 if frac < f0 else c0 + (c1 - c0) * (frac - f0) / max(1 - f0, 1e-9)
                    )
                stage = cur.sample(rng)
                obs, _ = env.reset(options={"stage": stage})
            if steps >= budget:
                break
        # GAE
        n = len(buf_r)
        adv = np.zeros(n)
        last = 0.0
        with torch.no_grad():
            v_last = float(net.value(torch.as_tensor(norm(obs), dtype=torch.float32)))
        for t in reversed(range(n)):
            ended, boot = buf_tv[t]
            if buf_d[t]:  # terminated (fall or drop): no bootstrap
                nv = 0.0
            elif ended:  # window ran out: bootstrap from the value of the final state
                nv = boot
            else:
                nv = buf_v[t + 1] if t + 1 < n else v_last
            delta = buf_r[t] + gamma * nv - buf_v[t]
            last = delta + gamma * lam * (0.0 if ended else 1.0) * last
            adv[t] = last
        ret = adv + np.array(buf_v)
        o_t = torch.as_tensor(np.array(buf_o), dtype=torch.float32)
        a_t = torch.as_tensor(np.array(buf_a), dtype=torch.float32)
        lp_t = torch.as_tensor(np.array(buf_lp), dtype=torch.float32)
        ad_t = torch.as_tensor((adv - adv.mean()) / (adv.std() + 1e-8), dtype=torch.float32)
        rt_t = torch.as_tensor(ret, dtype=torch.float32)
        kls, cfs, vls = [], [], []
        actor_on = update >= critic_warmup
        for _ in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, mb):
                idx = perm[i : i + mb]
                dist = net.dist(o_t[idx])
                lp = dist.log_prob(a_t[idx]).sum(-1)
                ratio = torch.exp(lp - lp_t[idx])
                s1 = ratio * ad_t[idx]
                s2 = torch.clamp(ratio, 1 - clip, 1 + clip) * ad_t[idx]
                pl = -torch.min(s1, s2).mean()
                vl = ((net.value(o_t[idx]) - rt_t[idx]) ** 2).mean()
                loss = (pl if actor_on else 0.0 * pl) + 0.5 * vl
                opt.zero_grad()
                loss.backward()
                if not actor_on:
                    for p in list(net.actor.parameters()) + [net.log_std]:
                        p.grad = None
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
                with torch.no_grad():
                    kls.append(float(((ratio - 1) - torch.log(ratio)).mean()))
                    cfs.append(float(((ratio - 1).abs() > clip).float().mean()))
                    vls.append(float(vl))
        kl = float(np.mean(kls))
        if actor_on:
            if kl > 2 * target_kl:
                lr = max(lr / 1.5, 1e-5)
            elif kl < target_kl / 2:
                lr = min(lr * 1.5, 1e-3)
            for g in opt.param_groups:
                g["lr"] = lr
        ev = 1 - np.var(ret - np.array(buf_v)) / (np.var(ret) + 1e-8)
        row = {
            "update": update,
            "env_steps": steps,
            "wall_s": wall_prev + time.perf_counter() - wall0,
            "stage": cur.current,
            "stage_idx": cur.idx,
            "approx_kl": kl,
            "clip_frac": float(np.mean(cfs)),
            "value_loss": float(np.mean(vls)),
            "explained_var": float(ev),
            "lr": lr,
            "std_mean": float(net.log_std.detach().exp().mean()),
            "reward_mean": float(np.mean(buf_r)),
            "actor_on": actor_on,
            "assist_cap": env.assist_cap,
        }
        for st in CURRICULUM:
            r8 = cur.rate(st)
            row[f"success/{st}"] = r8
            row[f"episodes/{st}"] = ep_count[st]
        for k, v2 in ep_terms.items():
            row[f"terms/{k}"] = float(np.mean(v2))
        ep_terms.clear()
        tr.update(row)
        update += 1
        if steps >= next_ckpt or steps >= budget:
            Policy(net, norm).save(run_dir / f"ckpt_{steps}.pt", {"steps": steps})
            next_ckpt += ckpt_every
    Policy(net, norm).save(run_dir / "final.pt", {"steps": steps})
    tr.close()
    state_path.unlink(missing_ok=True)
    return {
        "env_steps": steps,
        "wall_s": wall_prev + time.perf_counter() - wall0,
        "promotions": cur.promotions,
        "updates": update,
        "sessions": sessions,
    }


# --- behaviour cloning and DAgger --------------------------------------------------------


def fit_bc(
    obs: np.ndarray,
    act: np.ndarray,
    seed: int,
    *,
    epochs: int = 30,
    net: ActorCritic | None = None,
    norm: Normalizer | None = None,
    lr: float = 1e-3,
) -> tuple[ActorCritic, Normalizer, list[float]]:
    """Mean-squared error on the normalised expert arm targets (the actor mean only)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if norm is None:
        norm = Normalizer(OBS_DIM)
        norm.update(obs)
    net = net or ActorCritic(OBS_DIM, act.shape[1], -1.5)
    x = torch.as_tensor(norm(obs), dtype=torch.float32)
    y = torch.as_tensor(act, dtype=torch.float32)
    opt = torch.optim.Adam(net.actor.parameters(), lr=lr)
    losses = []
    n = len(x)
    for _ in range(epochs):
        perm = torch.as_tensor(rng.permutation(n))
        tot = 0.0
        for i in range(0, n, 1024):
            idx = perm[i : i + 1024]
            loss = ((net.actor(x[idx]) - y[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(idx)
        losses.append(tot / n)
    return net, norm, losses


def train_bc(cfg: dict, seed: int, run_dir: Path) -> dict:
    from .carry_data import load_demos

    torch.set_num_threads(1)
    t0 = time.perf_counter()
    demos = load_demos(success_only=True)
    masked = bool(cfg.get("mask_prev_action", False))
    obs = mask_prev(demos["obs"]) if masked else demos["obs"]
    net, norm, losses = fit_bc(obs, demos["action"], seed, epochs=cfg.get("epochs", 30))
    Policy(net, norm, masked).save(run_dir / "final.pt", {"steps": 0})
    tr = Tracker(run_dir)
    for i, loss in enumerate(losses):
        tr.update({"env_steps": 0, "epoch": i, "bc_loss": loss, "wall_s": time.perf_counter() - t0})
    tr.close()
    return {
        "env_steps": 0,
        "wall_s": time.perf_counter() - t0,
        "demo_samples": int(len(demos["obs"])),
        "demo_episodes": int(len(set(demos["episode"]))),
        "bc_loss_final": losses[-1],
    }


def train_dagger(cfg: dict, seed: int, run_dir: Path) -> dict:
    """DAgger (Ross et al. 2011): start from BC on the demonstrations, then each iteration
    roll out the current policy (with probability beta the expert acts instead, beta = 0.5 in
    the first iteration then 0), query the expert's arm targets on every visited state, add
    them to the data set and refit. Stages follow the same curriculum as the RL variants."""
    from .carry_data import load_demos, train_seeds

    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    budget = int(cfg["budget_steps"])
    iters = int(cfg.get("iterations", 10))
    per_iter = budget // iters
    demos = load_demos(success_only=True)
    obs_d, act_d = [demos["obs"]], [demos["action"]]
    net, norm, losses = fit_bc(demos["obs"], demos["action"], seed, epochs=cfg.get("epochs", 30))
    seeds = train_seeds()
    env = make_env(cfg, seed, seeds)
    env.want_expert = True
    cur = Curriculum(budget)
    tr = Tracker(run_dir)
    steps = queries = 0
    ep_count = defaultdict(int)
    for it in range(iters):
        beta = 0.5 if it == 0 else 0.0
        pol = Policy(net, norm)
        new_o, new_a = [], []
        n_it = 0
        while n_it < per_iter:
            stage = cur.sample(rng)
            obs, _ = env.reset(options={"stage": stage})
            done = False
            while not done:
                target = env.expert_target
                queries += 1
                new_o.append(obs)
                new_a.append(env.action_from_arm_targets(target))
                if rng.random() < beta:
                    obs, _, term, trunc, info = env.step(np.zeros(env.n_act), arm_targets=target)
                else:
                    obs, _, term, trunc, info = env.step(pol(obs))
                steps += 1
                n_it += 1
                done = term or trunc
            s = info["episode_summary"]
            cur.record(s["stage"], s["success"], steps)
            ep_count[s["stage"]] += 1
            tr.episode({"env_steps": steps, "iteration": it, "beta": beta, **s})
        obs_d.append(np.array(new_o, dtype=np.float32))
        act_d.append(np.array(new_a, dtype=np.float32))
        # warm start from the current policy and normaliser; fewer passes over the growing set
        net, norm, losses = fit_bc(
            np.concatenate(obs_d),
            np.concatenate(act_d),
            seed + it + 1,
            epochs=cfg.get("refit_epochs", 8),
            net=net,
            norm=norm,
        )
        row = {
            "iteration": it,
            "env_steps": steps,
            "expert_queries": queries,
            "dataset": int(sum(len(o) for o in obs_d)),
            "bc_loss": losses[-1],
            "wall_s": time.perf_counter() - t0,
            "stage": cur.current,
            "stage_idx": cur.idx,
        }
        for st in CURRICULUM:
            row[f"success/{st}"] = cur.rate(st)
            row[f"episodes/{st}"] = ep_count[st]
        tr.update(row)
        Policy(net, norm).save(run_dir / f"ckpt_{steps}.pt", {"steps": steps})
    Policy(net, norm).save(run_dir / "final.pt", {"steps": steps})
    tr.close()
    return {
        "env_steps": steps,
        "expert_queries": queries,
        "wall_s": time.perf_counter() - t0,
        "promotions": cur.promotions,
        "dataset": int(sum(len(o) for o in obs_d)),
    }


# --- CLI ----------------------------------------------------------------------------------


def run(config: Path, seed: int, session_budget_s: float | None = None) -> dict:
    cfg = yaml.safe_load(config.read_text())
    run_id = f"{cfg['name']}-s{seed}"
    run_dir = Path("runs") / run_id
    if (run_dir / "final.pt").exists():
        return json.loads((run_dir / "run.json").read_text())
    run_dir.mkdir(parents=True, exist_ok=True)
    resuming = (run_dir / "state.pt").exists()
    if resuming:
        meta = json.loads((run_dir / "run.partial.json").read_text())
        if meta["config_hash"] != config_hash(cfg):
            raise RuntimeError(f"{run_id}: config changed since the run started")
        out = train_ppo(cfg, seed, run_dir, None, session_budget_s)
        return _finish(run_dir, meta, out)
    for f in ("telemetry.jsonl", "episodes.jsonl"):
        (run_dir / f).unlink(missing_ok=True)
    meta = {
        "run_id": run_id,
        "config": cfg,
        "config_hash": config_hash(cfg),
        "code_hash": code_hash(),
        "seed": seed,
        "versions": versions(),
        "hardware": hardware(),
        "started": time.time(),
    }
    algo = cfg["algo"]
    if algo == "ppo":
        init_path = None
        if cfg.get("init_from"):
            init_path = Path("runs") / f"{cfg['init_from']}-s{seed}" / "final.pt"
            meta["init"] = str(init_path)
        (run_dir / "run.partial.json").write_text(json.dumps(meta, indent=1))
        out = train_ppo(cfg, seed, run_dir, init_path, session_budget_s)
        return _finish(run_dir, meta, out)
    elif algo == "bc":
        out = train_bc(cfg, seed, run_dir)
    elif algo == "dagger":
        out = train_dagger(cfg, seed, run_dir)
    else:
        raise ValueError(algo)
    return _finish(run_dir, meta, out)


def _finish(run_dir: Path, meta: dict, out: dict) -> dict:
    if out.get("paused"):
        return {**meta, **out}
    meta.update(out)
    meta["finished"] = time.time()
    (run_dir / "run.json").write_text(json.dumps(meta, indent=1))
    (run_dir / "run.partial.json").unlink(missing_ok=True)
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="robot_learning.policies.carry_rl")
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--session-budget-s", type=float, default=None)
    a = ap.parse_args(argv)
    out = run(a.config, a.seed, a.session_budget_s)
    keys = ("run_id", "env_steps", "wall_s", "paused")
    print(json.dumps({k: out[k] for k in keys if k in out}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["ARMS", "Policy", "run", "train_ppo", "train_bc", "train_dagger", "fit_bc"]
