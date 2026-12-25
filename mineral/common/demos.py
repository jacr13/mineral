import hashlib
import json
import os

import torch


def corrupt_demos(d, sigma, seed):
    """Gaussian corruption of a demonstration pool, the algorithm of scripts/focus/make_noisy_demos.py (writer R62 / R63).

    Every observation gets independent noise of sigma x that dimension's std over the valid steps of the whole pool; the
    draws come from a dedicated CPU generator seeded with `seed`, one (n, T + 1, ...) block per observation key in key
    order, so next_obs[t] gets the same noise as obs[t + 1] and the last next_obs of each episode its own draw. The same
    seed gives the same standard Gaussian draws at every sigma (sigma 4 = twice sigma 2's noise). Works on CPU tensors,
    returns a new dict (the input is not modified); actions, rewards and done flags are unchanged."""
    g = torch.Generator().manual_seed(int(seed))
    lengths = d["lengths"]
    out = dict(d)
    out["obs"], out["next_obs"] = {}, {}
    for k, o in d["obs"].items():
        n, T = o.shape[:2]
        valid = torch.arange(T)[None, :] < lengths[:, None]
        std = o[valid].float().std(0)
        eps = torch.randn((n, T + 1) + o.shape[2:], generator=g) * (float(sigma) * std)
        out["obs"][k] = o + eps[:, :T].to(o.dtype)
        out["next_obs"][k] = d["next_obs"][k] + eps[:, 1 : T + 1].to(o.dtype)
    return out


def obs_digest(obs, next_obs=None):
    """sha256 (first 16 hex digits) of the observation tensors as loaded (keys in order; next_obs after obs)."""
    h = hashlib.sha256()
    for part in (obs, next_obs):
        if part is None:
            continue
        items = part.items() if isinstance(part, dict) else [("", part)]
        for k, v in items:
            h.update(str(k).encode())
            h.update(v.detach().to("cpu").contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def get_demos(device, path="", n_trajs=None, subsample_factor=1, max_len=None, trim_start=None, noise_sigma=None,
              noise_seed=None, noise_seed_base=None, noise_seed_seeds=None, run_seed=None, append_norm=None):
    """Load and optionally subsample demonstration data from a given path.

    Args:
        device (torch.device): Device to load the data onto.
        path (str): Path to the demonstration data file.
        n_trajs (int): Number of demonstration trajectories to load.
        subsample_factor (int): Factor for time subsampling (dim=1).
            1 = no subsampling; >1 keeps every nth step with a random start.
        max_len (int or None): keep only the first max_len steps of every trajectory (writer R50 (3), short
            demonstrations); None keeps them whole. Applied after subsampling.
        trim_start (int or None): drop the first trim_start steps of every trajectory (writer R54: the demonstrations
            without the expert's start from rest); applied before max_len, so max_len counts from the new start.
            Every trajectory must run past the cut (its first done after it).
        noise_sigma (float or None): corrupt the observations of the whole clean pool in the job (corrupt_demos, the
            algorithm of make_noisy_demos.py) before anything else; writer R63, repeated corruption draws without
            shipping files. None = the file as is.
        noise_seed (int or None): the corruption seed. Or noise_seed_base + noise_seed_seeds.index(run_seed): one draw per
            training seed (run_seed = the run's seed, passed by the agent).

        append_norm (list [a, b] or None): append the Euclidean norm of channels a:b to every observation tensor of
            obs and next_obs (writer R75: [0, 3] = the Warp Drone's target distance, as the env's obs_frame
            'relative_dist' does for learner states); applied to the raw file values, before any normalisation.

    Returns:
        dict: keys include "obs", optional "next_obs", "act", "done", "rew",
              and "expert_return" (mean return over first n_trajs, no subsample).
    """
    assert os.path.exists(path), f"Demos path: {path} does not exist"
    assert n_trajs is not None, "n_trajs must be specified"
    assert subsample_factor >= 1, "subsample_factor must be >= 1"

    n_trajs = int(n_trajs)
    subsample_factor = int(subsample_factor)

    noise_sigma = None if noise_sigma in (None, "null", "none") else float(noise_sigma)
    noise_info = None
    if noise_sigma is not None:
        if noise_seed_base is not None:
            assert noise_seed is None, "give noise_seed or noise_seed_base, not both"
            seeds = [int(x) for x in noise_seed_seeds]
            assert run_seed is not None and int(run_seed) in seeds, f"run seed {run_seed} not in noise_seed_seeds {seeds}"
            noise_seed = int(noise_seed_base) + seeds.index(int(run_seed))
        assert noise_seed is not None, "noise_sigma needs noise_seed or noise_seed_base"
        clean = torch.load(path, map_location="cpu")
        assert "noise" not in os.path.basename(path), f"noise_sigma expects a clean pool, got {path}"
        demos_raw = corrupt_demos(clean, noise_sigma, int(noise_seed))
        noise_info = dict(source=os.path.basename(path), pool_episodes=int(clean["lengths"].shape[0]), sigma=noise_sigma,
                          noise_seed=int(noise_seed), run_seed=None if run_seed is None else int(run_seed))
        del clean
    else:
        demos_raw = torch.load(path, map_location=device)

    # Random start offsets per trajectory, reused for all fields
    starts = None
    if subsample_factor > 1:
        starts = torch.randint(0, subsample_factor, (n_trajs,), device=device)

    def _slice(tensor):
        return tensor[:n_trajs, ...]

    def _subsample(tensor):
        # No time dimension → skip
        if tensor.ndim < 2 or subsample_factor == 1:
            return tensor
        # Build per-traj views with the shared random starts
        subs = [tensor[i, int(starts[i].item()) :: subsample_factor, ...] for i in range(tensor.shape[0])]
        # Trim to the shortest length so stacking works
        min_len = min(t.shape[0] for t in subs)
        subs = [t[:min_len, ...] for t in subs]
        return torch.stack(subs, dim=0)

    max_len = None if max_len in (None, "null", "none") else int(max_len)
    trim_start = None if trim_start in (None, "null", "none", 0) else int(trim_start)
    if trim_start is not None:
        d0 = demos_raw["done"][:n_trajs]
        first = torch.where(d0.any(1), (d0 == 1).float().argmax(1), torch.full_like(d0[:, 0], d0.shape[1]).long())
        assert int(first.min()) > trim_start, f"trim_start {trim_start}: a demonstration ends at step {int(first.min())}"

    def slice_and_subsample(t):
        t = _slice(t.to(device))
        t = _subsample(t) if subsample_factor > 1 else t
        if trim_start is not None and t.ndim >= 2:
            t = t[:, trim_start:, ...]
        if max_len is not None and t.ndim >= 2:
            assert t.shape[1] >= max_len, f"max_len {max_len} exceeds the demonstrations' {t.shape[1]} steps"
            t = t[:, :max_len, ...]
        return t

    def process_obs_like(x):
        if isinstance(x, dict):
            return {k: slice_and_subsample(v) for k, v in x.items()}
        else:
            return slice_and_subsample(x)

    demos = {}

    # obs (dict or tensor)
    demos["obs"] = process_obs_like(demos_raw["obs"])

    # next_obs (dict or tensor)
    demos["next_obs"] = process_obs_like(demos_raw["next_obs"])

    if append_norm not in (None, "null", "none"):
        a, b = (int(x) for x in append_norm)

        def _app(t):
            return torch.cat([t, torch.linalg.vector_norm(t[..., a:b], dim=-1, keepdim=True)], -1)

        for key in ("obs", "next_obs"):
            x = demos[key]
            demos[key] = {k: _app(v) for k, v in x.items()} if isinstance(x, dict) else _app(x)

    # act, done, rew
    for key in ("act", "done", "rew"):
        demos[key] = slice_and_subsample(demos_raw[key])

    # Ensure that done=1 stays 1 after first terminal in subsampled data
    done = demos["done"]
    for i in range(done.shape[0]):
        done_idx = (done[i] == 1).nonzero(as_tuple=True)[0]
        if len(done_idx) > 0:
            first_done = done_idx[0].item()
            done[i, first_done + 1 :] = 1
    demos["done"] = done

    # Mean expert return over selected trajectories (no subsampling, but first n_trajs)
    rew = _slice(demos_raw["rew"].to(device))
    demos["expert_return"] = rew.sum(dim=1).mean().item()

    if noise_info is not None:
        noise_info.update(n_trajs=n_trajs, obs_digest=obs_digest(demos["obs"], demos["next_obs"]))
        demos["noise_info"] = noise_info
        print("demos-noise: " + json.dumps(noise_info), flush=True)

    return demos
