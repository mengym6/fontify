"""Global mode quotas, no-replacement cycles and deterministic per-draw seeds."""

from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
import math
import random
from typing import NamedTuple


class Draw(NamedTuple):
    index: int
    mode: str
    seed: int


MODES = ("BF", "JT", "FULL")
DEFAULT_MODE_CYCLE = ("BF", "FULL", "BF", "FULL", "JT", "BF", "FULL", "BF", "FULL", "BF")
DEFAULT_MODE_RATIOS = tuple(DEFAULT_MODE_CYCLE.count(m) / len(DEFAULT_MODE_CYCLE) for m in MODES)


def _validate_mode_cycle(cycle):
    cycle = tuple(cycle)
    if not cycle or set(cycle) != set(MODES):
        raise ValueError("mode cycle must contain only and all of BF, JT, FULL")
    return cycle


def quotas(start, count, cycle=DEFAULT_MODE_CYCLE):
    """Every consecutive ten slots contain 5 BF, 1 JT and 4 FULL by default."""
    cycle = _validate_mode_cycle(cycle)
    period = len(cycle)
    return Counter({m: count // period * cycle.count(m) for m in MODES}) + Counter(
        cycle[(start + k) % period] for k in range(count % period)
    )


def epoch_draw_count(epoch, records, effective_batch):
    """Round cumulative exposure to whole updates (no discarded tail or DDP padding)."""

    def updates(n):
        return (n * records + effective_batch // 2) // effective_batch

    return (updates(epoch + 1) - updates(epoch)) * effective_batch


class ModeSampler:
    """Plan once in global order. All ranks reproduce it and take disjoint strides.

    Iteration and DataLoader prefetch never advance the committed cursor. The
    trainer advances it only after a completed optimizer update on all ranks.
    """

    def __init__(self, records, weights, seed=0, mode_cycle=DEFAULT_MODE_CYCLE):
        self.rows = records
        self.ids = [r["record_id"] for r in records]
        if len(set(self.ids)) != len(records):
            raise ValueError("duplicate record_id in training manifest")
        self.weights = list(map(float, weights))
        if len(self.weights) != len(records) or not all(
            math.isfinite(w) and w > 0 for w in self.weights
        ):
            raise ValueError("one positive finite sampling weight is required per record")
        self.mode_cycle = _validate_mode_cycle(mode_cycle)
        self.mode_ratios = tuple(self.mode_cycle.count(m) / len(self.mode_cycle) for m in MODES)
        self.pools = {
            m: [i for i, r in enumerate(records) if r["has_jt" if m == "JT" else "has_bf"]]
            for m in MODES
        }
        if not all(self.pools.values()):
            raise ValueError("all three mode pools must be non-empty")
        signature = dict(
            mode_cycle=list(self.mode_cycle),
            records=[
                (r["record_id"], r["pool_type"], r["calligrapher"], r["has_bf"], r["has_jt"], w)
                for r, w in zip(records, self.weights)
            ],
        )
        self.identity = hashlib.sha256(json.dumps(signature).encode()).hexdigest()
        self.rng = random.Random(seed)
        self.queues = {m: [] for m in MODES}
        self.cycles = Counter()
        self.counts = [0] * len(records)  # keyed by the sealed, unique manifest order
        self.epoch, self.cursor, self.plan = -1, 0, []

    def begin(self, epoch, size):
        if epoch == self.epoch:
            if size != len(self.plan):
                raise ValueError("cannot resize an existing epoch")
            return
        if epoch != self.epoch + 1 or self.cursor != len(self.plan) or size < 1:
            raise ValueError("finish the current epoch before advancing")
        counts = quotas(sum(self.counts), size, self.mode_cycle)
        # Reserve the scarce BF-eligible population first. The JT quota can
        # then favor previously unseen JT-only records. Shuffle training order below.
        modes = ["BF"] * counts["BF"] + ["FULL"] * counts["FULL"]
        self.rng.shuffle(modes)
        modes.extend(["JT"] * counts["JT"])
        seen = Counter()
        self.plan = []
        for mode in modes:
            q = self.queues[mode]
            if not q:
                # Weighted random permutation is only a tiebreaker. Each cycle
                # visits the eligible population exactly once before refilling.
                q.extend(
                    sorted(self.pools[mode], key=lambda i: self.rng.expovariate(self.weights[i]))
                )
                self.cycles[mode] += 1
            pos = min(range(len(q)), key=lambda j: (seen[q[j]] > 0, self.counts[q[j]], seen[q[j]]))
            i = q.pop(pos)
            seen[i] += 1
            self.counts[i] += 1
            self.plan.append(Draw(i, mode, self.rng.getrandbits(63)))
        # Interleave the modes without reordering a mode's no-replacement cycle.
        # This matters when a queue refills part-way through an epoch.
        by_mode = {m: iter([d for d in self.plan if d.mode == m]) for m in MODES}
        self.rng.shuffle(modes)
        self.plan = [next(by_mode[m]) for m in modes]
        self.epoch, self.cursor = epoch, 0

    def shard(self, rank=0, world=1):
        if not 0 <= rank < world or self.cursor % world or len(self.plan) % world:
            raise ValueError("epoch and cursor must shard without padding")
        return self.plan[self.cursor + rank :: world]

    def advance(self, global_count):
        if global_count < 1 or self.cursor + global_count > len(self.plan):
            raise ValueError("invalid consumed draw count")
        self.cursor += global_count

    def state_dict(self):
        return deepcopy(
            dict(
                identity=self.identity,
                rng=self.rng.getstate(),
                queues=self.queues,
                cycles=dict(self.cycles),
                counts=self.counts,
                epoch=self.epoch,
                cursor=self.cursor,
                plan=[tuple(x) for x in self.plan],
            )
        )

    def load_state_dict(self, state):
        if self.identity != state["identity"]:
            raise ValueError("sampler manifest, weights or mode cycle changed")
        state = deepcopy(state)
        self.rng.setstate(state["rng"])
        self.queues, self.counts = state["queues"], state["counts"]
        self.cycles = Counter(state["cycles"])
        self.epoch, self.cursor = state["epoch"], state["cursor"]
        self.plan = [Draw(*x) for x in state["plan"]]

    def statistics(self):
        if self.cursor != len(self.plan):
            raise ValueError("completed-epoch statistics require all draws to be consumed")
        hits = Counter(d.index for d in self.plan)

        def summary(indices):
            indices = list(indices)
            total = sum(self.counts[i] for i in indices)
            return dict(
                records=len(indices),
                uses=sum(hits[i] for i in indices),
                unique=sum(i in hits for i in indices),
                cumulative_uses=total,
                cumulative_unique=sum(self.counts[i] > 0 for i in indices),
                min=min(self.counts[i] for i in indices),
                max=max(self.counts[i] for i in indices),
                mean=total / len(indices),
            )

        def groups(key):
            result = defaultdict(list)
            for i, row in enumerate(self.rows):
                result[row[key]].append(i)
            return {name: summary(ix) for name, ix in result.items()}

        return dict(
            epoch=self.epoch,
            modes=dict(Counter(d.mode for d in self.plan)),
            records=summary(range(len(self.rows))),
            repeats=len(self.plan) - len(hits),
            by_pool=groups("pool_type"),
            by_author=groups("calligrapher"),
            cumulative_by_record=dict(zip(self.ids, self.counts)),
        )
