import os

import torch


def get_demos(device, path="", n_trajs=None, subsample_factor=1, max_len=None, trim_start=None):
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

    Returns:
        dict: keys include "obs", optional "next_obs", "act", "done", "rew",
              and "expert_return" (mean return over first n_trajs, no subsample).
    """
    assert os.path.exists(path), f"Demos path: {path} does not exist"
    assert n_trajs is not None, "n_trajs must be specified"
    assert subsample_factor >= 1, "subsample_factor must be >= 1"

    n_trajs = int(n_trajs)
    subsample_factor = int(subsample_factor)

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

    return demos
