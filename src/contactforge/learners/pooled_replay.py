import numpy as np
import torch

from contactforge.replay_buffer import _make_fields, split_distances, join_distances


class GPUReplayPool:
    def __init__(
        self,
        capacity,
        page_steps,
        device,
        *,
        num_joints,
        context_dim,
        num_actions=None,
        num_objects=1,
        replace_fraction=0.25,
        min_pages=64,
        seed=0,
        contact_dim=20,
        distance_dtype=None,
    ):
        if capacity < 1 or page_steps < 1 or not 0 < replace_fraction <= 1:
            raise ValueError('Invalid shared replay capacity or refresh fraction')
        self.capacity, self.page_steps = capacity, page_steps
        self.device = torch.device(device)
        self.replace_fraction, self.min_pages = replace_fraction, min_pages
        self.rng = np.random.default_rng(seed)
        self.fields = _make_fields(
            num_joints, context_dim, num_actions, num_objects, contact_dim, distance_dtype
        )
        self.data = {}
        for key, (width, dtype) in self.fields.items():
            if key in ('s1', 'd1'):
                continue
            shape = (capacity, page_steps + (key in ('s', 'd')))
            if isinstance(width, int):
                shape += (width,)
            self.data[key] = torch.empty(shape, dtype=dtype, device=device)
        self.owner = np.full(capacity, -1, np.int32)
        self.environment = np.full(capacity, -1, np.int32)
        self.length = np.zeros(capacity, np.int32)
        self.generation = np.zeros(capacity, np.int64)
        self.previous = np.full(capacity, -1, np.int64)
        self.previous_generation = np.zeros(capacity, np.int64)
        self.following = np.full(capacity, -1, np.int64)
        self.following_generation = np.zeros(capacity, np.int64)
        self.first_episode_step = np.zeros(capacity, np.int64)
        self.terminal = np.zeros(capacity, bool)
        self.active = np.zeros(capacity, bool)
        self.views, self.slot_cache = [], {}
        self.used = self.serial = self.written_transitions = 0
        self.replaced_pages = self.refresh_cycles = 0
        self.refresh_slots = np.empty(0, np.int64)
        self.refresh_position = 0
        self.refresh_target = max(1, int(round(capacity * replace_fraction)))
        self.last_replaced_slots = np.empty(0, np.int64)

    @property
    def payload_bytes(self):
        return sum(x.numel() * x.element_size() for x in self.data.values())

    def sequence(self, num_envs):
        streams = num_envs + sum(v.N for v in self.views)
        if streams + (len(self.views) + 1) * self.min_pages + self.refresh_target > self.capacity:
            raise ValueError('Pool too small for active streams, history floor and refresh quota')
        view = SequenceReplay(self, len(self.views), num_envs)
        self.views.append(view)
        return view

    def slots(self, sequence):
        if sequence not in self.slot_cache:
            self.slot_cache[sequence] = np.flatnonzero(self.owner[: self.used] == sequence)
        return self.slot_cache[sequence]

    def _begin_refresh(self):
        protected = self.active.copy()
        for view in self.views:
            slots = self.slots(view.sequence_id)

            slots = slots[~self.active[slots] & (self.length[slots] > 0)]
            if len(slots):
                newest = (
                    slots[np.argsort(self.generation[slots])[-self.min_pages :]]
                    if self.min_pages
                    else []
                )
                protected[newest] = True
        eligible = np.flatnonzero(~protected & (self.owner >= 0))
        if len(eligible) < self.refresh_target:
            raise RuntimeError('Not enough completed, unprotected pages for the refresh quota')

        self.refresh_slots = self.rng.choice(eligible, self.refresh_target, replace=False)
        self.refresh_position = 0

    def _allocate(self, count):
        result, replaced = [], []
        free = min(count, self.capacity - self.used)
        if free:
            slots = np.arange(self.used, self.used + free)
            result.append(slots)
            self.active[slots] = True
            self.used += free
            count -= free
        while count:
            if self.refresh_position == len(self.refresh_slots):
                self._begin_refresh()
            take = min(count, len(self.refresh_slots) - self.refresh_position)
            slots = self.refresh_slots[self.refresh_position : self.refresh_position + take]
            result.append(slots.copy())
            replaced.append(slots.copy())
            self.active[slots] = True
            self.refresh_position += take
            self.replaced_pages += take
            count -= take
            if self.refresh_position == len(self.refresh_slots):
                self.refresh_cycles += 1
        self.last_replaced_slots = np.concatenate(replaced) if replaced else np.empty(0, np.int64)
        return np.concatenate(result).astype(np.int64)

    @torch.no_grad()
    def append(self, view, transition):
        transition = split_distances(transition, self.fields)
        self.last_replaced_slots = np.empty(0, np.int64)
        done = transition['done'].detach().cpu().numpy().astype(bool)
        empty = np.flatnonzero(view.current < 0)
        if len(empty):
            slots = self._allocate(len(empty))
            old_owners = self.owner[slots].copy()
            previous = view.tail[empty]
            valid = (previous >= 0) & (
                self.generation[previous.clip(0)] == view.tail_generation[empty]
            )
            previous = np.where(valid, previous, -1)

            valid &= ~np.isin(previous, slots)
            previous = np.where(valid, previous, -1)
            self.previous[slots] = previous
            self.previous_generation[slots] = np.where(valid, self.generation[previous.clip(0)], 0)
            self.serial += 1
            self.generation[slots] = self.serial
            self.owner[slots], self.environment[slots] = view.sequence_id, empty
            self.length[slots], self.active[slots], self.terminal[slots] = 0, True, False
            self.following[slots] = -1
            self.first_episode_step[slots] = (
                transition['ep_step'][torch.as_tensor(empty, device=self.device)].cpu().numpy()
            )
            self.following[previous[valid]] = slots[valid]
            self.following_generation[previous[valid]] = self.generation[slots[valid]]
            view.current[empty] = slots
            for owner in np.unique(np.append(old_owners, view.sequence_id)):
                self.slot_cache.pop(int(owner), None)
        slots = view.current.copy()
        offsets = self.length[slots].copy()
        ids = torch.as_tensor(slots, device=self.device)
        positions = torch.as_tensor(offsets, device=self.device)
        for key, target in self.data.items():
            target[ids, positions] = transition[key].detach().to(target.dtype)
        self.data['s'][ids, positions + 1] = transition['s1'].detach()
        if 'd' in self.data:
            self.data['d'][ids, positions + 1] = transition['d1'].detach().to(self.data['d'].dtype)
        self.length[slots] += 1
        self.terminal[slots] = done
        finished = done | (self.length[slots] == self.page_steps)
        self.active[slots[finished]] = False
        view.tail[finished] = np.where(done[finished], -1, slots[finished])
        view.tail_generation[finished] = self.generation[slots[finished]]
        view.current[finished] = -1
        view.size += 1
        self.written_transitions += view.N

    def _candidates(self, sequence, count):
        slots = self.slots(sequence)
        sizes = self.length[slots]
        cumulative = sizes.cumsum()
        if not len(cumulative) or cumulative[-1] == 0:
            raise RuntimeError('Sequence has no collected replay data')
        draw = self.rng.integers(0, cumulative[-1], count)
        index = np.searchsorted(cumulative, draw, side='right')
        offsets = draw - np.where(index > 0, cumulative[(index - 1).clip(0)], 0)
        return slots[index], offsets

    def _backward(self, slots, offsets, steps, pad_episode):
        pages, positions = [], []
        valid = np.ones(len(slots), bool)
        slots, offsets = slots.copy(), offsets.copy()
        for i in range(steps):
            pages.append(slots.copy())
            positions.append(offsets.copy())
            if i == steps - 1:
                break
            crossing = offsets == 0
            previous = self.previous[slots]
            linked = (previous >= 0) & (
                self.generation[previous.clip(0)] == self.previous_generation[slots]
            )
            padding = crossing & ~linked & (self.first_episode_step[slots] == 0) & pad_episode
            valid &= ~(crossing & ~linked & ~padding)
            move = crossing & linked
            slots = np.where(move, previous, slots)
            offsets = np.where(move, self.length[slots] - 1, np.maximum(offsets - 1, 0))
        return np.stack(pages[::-1], 1), np.stack(positions[::-1], 1), valid

    def _forward(self, slots, offsets, steps):
        pages, positions, masks = [], [], []
        valid, alive = np.ones(len(slots), bool), np.ones(len(slots), bool)
        slots, offsets = slots.copy(), offsets.copy()
        for i in range(steps):
            pages.append(slots.copy())
            positions.append(offsets.copy())
            masks.append(alive.copy())
            if i == steps - 1:
                break
            at_end = offsets + 1 == self.length[slots]
            alive &= ~(at_end & self.terminal[slots])
            following = self.following[slots]
            linked = (following >= 0) & (
                self.generation[following.clip(0)] == self.following_generation[slots]
            )
            valid &= ~(alive & at_end & ~linked)
            move = alive & at_end & linked
            offsets = np.where(move, 0, np.where(alive & ~at_end, offsets + 1, offsets))
            slots = np.where(move, following, slots)
        return np.stack(pages, 1), np.stack(positions, 1), np.stack(masks, 1), valid

    def sample_indices(self, sequence, count, steps, history=False):
        pages, positions, masks = [], [], []
        remaining = count
        for _ in range(64):
            slots, offsets = self._candidates(sequence, max(2 * remaining, 32))
            if history:
                p, t, valid = self._backward(slots, offsets, steps, True)
                m = np.ones_like(p, bool)
            else:
                p, t, m, valid = self._forward(slots, offsets, steps)
            selected = np.flatnonzero(valid)[:remaining]
            pages.append(p[selected])
            positions.append(t[selected])
            masks.append(m[selected])
            remaining -= len(selected)
            if not remaining:
                return tuple(
                    torch.as_tensor(np.concatenate(x), device=self.device)
                    for x in (pages, positions, masks)
                )
        raise RuntimeError('Collect more data: no sufficient contiguous replay windows')

    def sample_windows(self, sequence, count, steps):
        pages, positions, mask = self.sample_indices(sequence, count, steps)
        result = {k: self.data[k][pages, positions] for k in ('s', 'a', 'xi', 'f')}
        result['s1'] = self.data['s'][pages, positions + 1]
        if 'd' in self.data:
            result['d'] = self.data['d'][pages, positions]
            result['d1'] = self.data['d'][pages, positions + 1]
        result['mask'] = mask.float()
        return join_distances(result)

    def sample_starts(self, sequence, count, steps):
        pages, positions, _ = self.sample_indices(sequence, count, steps, history=True)
        history = {k: self.data[k][pages, positions] for k in ('s', 'a_prev', 'xi', 'f')}
        if 'd' in self.data:
            history['d'] = self.data['d'][pages, positions]
        history = join_distances(history)
        return {k: value[:, -1] for k, value in history.items()}, history

    def report(self):
        return dict(
            capacity_pages=self.capacity,
            page_steps=self.page_steps,
            capacity_transitions=self.capacity * self.page_steps,
            payload_gib=self.payload_bytes / 2**30,
            used_pages=self.used,
            valid_transitions=int(self.length.sum()),
            written_transitions=self.written_transitions,
            replaced_pages=self.replaced_pages,
            refresh_cycles=self.refresh_cycles,
            refresh_target_pages=self.refresh_target,
            refresh_progress_pages=self.refresh_position,
            sequences=[
                dict(
                    sequence=v.sequence_id,
                    pages=len(self.slots(v.sequence_id)),
                    transitions=int(self.length[self.slots(v.sequence_id)].sum()),
                )
                for v in self.views
            ],
        )


class SequenceReplay:
    def __init__(self, pool, sequence_id, num_envs):
        self.pool, self.sequence_id, self.N = pool, sequence_id, num_envs
        self.device = self.sample_device = pool.device
        self.T, self.size = pool.capacity * pool.page_steps, 0
        self.current = np.full(num_envs, -1, np.int64)
        self.tail = np.full(num_envs, -1, np.int64)
        self.tail_generation = np.zeros(num_envs, np.int64)
        self.last_policy_sources = {}

    def add(self, transition):
        self.pool.append(self, transition)

    def sample_windows(self, count, steps):
        return self.pool.sample_windows(self.sequence_id, count, steps)

    def sample_starts(self, count, steps):
        return self.pool.sample_starts(self.sequence_id, count, steps)

    def to(self, device):
        if torch.device(device) != self.device:
            raise ValueError('The shared replay pool stays on its configured device')
        return self
