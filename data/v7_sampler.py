"""Deterministic homogeneous microbatch windows, stratified JT subpools and resumable seeds."""

from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
import math
import random


class Draw(tuple):
    """Single planned draw; stays a 5-tuple when ref is dynamic (legacy parity) and expands
    to a 7-tuple when explicit `ref_index` / `ref_id` is pre-assigned."""

    _fields = (
        "index",
        "mode",
        "seed",
        "win_mode_count",
        "win_bf_active_count",
        "ref_index",
        "ref_id",
    )

    def __new__(
        cls,
        index,
        mode,
        seed,
        win_mode_count=0,
        win_bf_active_count=0,
        ref_index=None,
        ref_id=None,
    ):
        if ref_index is None and ref_id is None:
            return super().__new__(cls, (index, mode, seed, win_mode_count, win_bf_active_count))
        return super().__new__(
            cls, (index, mode, seed, win_mode_count, win_bf_active_count, ref_index, ref_id)
        )

    def __getnewargs__(self):
        return tuple(self)

    @property
    def index(self):
        return self[0]

    @property
    def mode(self):
        return self[1]

    @property
    def seed(self):
        return self[2]

    @property
    def win_mode_count(self):
        return self[3]

    @property
    def win_bf_active_count(self):
        return self[4]

    @property
    def ref_index(self):
        return self[5] if len(self) >= 6 else None

    @property
    def ref_id(self):
        return self[6] if len(self) >= 7 else None

    def _asdict(self):
        return {
            "index": self.index,
            "mode": self.mode,
            "seed": self.seed,
            "win_mode_count": self.win_mode_count,
            "win_bf_active_count": self.win_bf_active_count,
            "ref_index": self.ref_index,
            "ref_id": self.ref_id,
        }

    def _replace(self, **kwargs):
        data = self._asdict()
        for k, v in kwargs.items():
            if k not in data:
                raise ValueError(f"Got unexpected field names: {k!r}")
            data[k] = v
        return Draw(**data)

    def __repr__(self):
        if self.ref_index is None and self.ref_id is None:
            return (
                f"Draw(index={self.index!r}, mode={self.mode!r}, seed={self.seed!r}, "
                f"win_mode_count={self.win_mode_count!r}, "
                f"win_bf_active_count={self.win_bf_active_count!r})"
            )
        return (
            f"Draw(index={self.index!r}, mode={self.mode!r}, seed={self.seed!r}, "
            f"win_mode_count={self.win_mode_count!r}, "
            f"win_bf_active_count={self.win_bf_active_count!r}, "
            f"ref_index={self.ref_index!r}, ref_id={self.ref_id!r})"
        )


MODES = ("BF", "JT", "FULL")
SUBPOOLS = ("BF", "FULL", "JT_DUAL", "JT_ONLY")
DEFAULT_MODE_CYCLE = ("BF", "BF", "JT", "BF", "BF", "BF", "FULL", "BF", "JT", "BF")
DEFAULT_MODE_RATIOS = tuple(DEFAULT_MODE_CYCLE.count(m) / len(DEFAULT_MODE_CYCLE) for m in MODES)
SAMPLER_VERSION = 2


def is_mode_eligible(record, mode, allow_jt_only_full=False):
    """Shared CalliPhase mode eligibility predicate used by samplers and datasets.

    - BF: requires `has_bf`
    - JT: requires `has_jt`
    - FULL: all records when `allow_jt_only_full=True` (B1+: 1,040), else `has_bf` (B0: 846)
    """
    if mode == "BF":
        return bool(record.get("has_bf", False))
    if mode == "JT":
        return bool(record.get("has_jt", False))
    if mode == "FULL":
        return True if allow_jt_only_full else bool(record.get("has_bf", False))
    return False


def _validate_mode_cycle(cycle):
    cycle = tuple(cycle)
    if not cycle or not set(cycle).issubset(MODES):
        raise ValueError("mode cycle must contain at least one mode and only BF, JT, FULL")
    return cycle


def quotas(start, count, cycle=DEFAULT_MODE_CYCLE):
    """Allocate `count` slots along `cycle` starting from cumulative index `start`."""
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
    """Plan deterministic mode-homogeneous microbatch windows once in global order.

    Every effective update window (`update_size`, default 64) is partitioned into
    `update_size // microbatch_size` homogeneous microbatches following `mode_cycle`.
    JT draws are stratified into independent `JT_DUAL` and `JT_ONLY` no-replacement
    subpools so `jt_only` records never cluster across epochs. Each Draw carries its
    window's exact global mode count and active Local BF count for unbiased gradient
    accumulation across arbitrary ranks and microbatch counts.
    """

    def __init__(
        self,
        records,
        weights,
        seed=0,
        mode_cycle=DEFAULT_MODE_CYCLE,
        microbatch_size=2,
        update_size=64,
        author_balance_power=0.0,
        sampler_mode="v2",
        allow_jt_only_full=False,
    ):
        self.rows = records
        self.ids = [r["record_id"] for r in records]
        if len(set(self.ids)) != len(records):
            raise ValueError("duplicate record_id in training manifest")
        self.weights = list(map(float, weights))
        if len(self.weights) != len(records) or not all(
            math.isfinite(w) and w > 0 for w in self.weights
        ):
            raise ValueError("one positive finite sampling weight is required per record")
        self.author_balance_power = float(author_balance_power)
        if not math.isfinite(self.author_balance_power) or self.author_balance_power < 0.0:
            raise ValueError("author_balance_power must be finite and non-negative")
        if microbatch_size < 1 or update_size < 1 or update_size % microbatch_size:
            raise ValueError("update_size must be a positive multiple of microbatch_size")
        self.microbatch_size = int(microbatch_size)
        self.update_size = int(update_size)
        self.mode_cycle = _validate_mode_cycle(mode_cycle)
        if sampler_mode not in ("v2", "naive_random"):
            raise ValueError(f"unknown sampler mode: {sampler_mode}")
        self.sampler_mode = sampler_mode
        self.allow_jt_only_full = bool(allow_jt_only_full)
        self.mode_ratios = tuple(self.mode_cycle.count(m) / len(self.mode_cycle) for m in MODES)
        self.pools = {
            m: [
                i
                for i, r in enumerate(records)
                if is_mode_eligible(r, m, allow_jt_only_full=self.allow_jt_only_full)
            ]
            for m in MODES
        }
        if not all(self.pools[m] for m in self.mode_cycle):
            raise ValueError("every mode in the cycle needs a non-empty pool")
        self.subpools = {
            "BF": list(self.pools["BF"]),
            "FULL": list(self.pools["FULL"]),
            "JT_DUAL": [i for i in self.pools["JT"] if records[i]["has_bf"]],
            "JT_ONLY": [i for i in self.pools["JT"] if not records[i]["has_bf"]],
        }
        self._subpool_fracs = {}
        if self.author_balance_power > 0.0:
            for sp, pool in self.subpools.items():
                if not pool:
                    self._subpool_fracs[sp] = {}
                    continue
                ac = Counter(records[i]["calligrapher"] for i in pool)
                raw = {i: (1.0 / ac[records[i]["calligrapher"]]) ** self.author_balance_power for i in pool}
                total = math.fsum(raw.values())
                self._subpool_fracs[sp] = {i: w / total for i, w in raw.items()}
        signature = dict(
            sampler_version=SAMPLER_VERSION,
            mode_cycle=list(self.mode_cycle),
            microbatch_size=self.microbatch_size,
            update_size=self.update_size,
            records=[
                (r["record_id"], r["pool_type"], r["calligrapher"], r["has_bf"], r["has_jt"], w)
                for r, w in zip(records, self.weights)
            ],
        )
        if self.author_balance_power > 0.0:
            signature["author_balance_power"] = self.author_balance_power
        if self.sampler_mode != "v2":
            signature["sampler_mode"] = self.sampler_mode
        if self.allow_jt_only_full:
            signature["allow_jt_only_full"] = True
        self.identity = hashlib.sha256(json.dumps(signature).encode()).hexdigest()
        self.rng = random.Random(seed)
        self.queues = {sp: [] for sp in SUBPOOLS}
        self.cycles = Counter()
        self.subpool_counts = {sp: [0] * len(records) for sp in SUBPOOLS}
        self.counts = [0] * len(records)
        self.mb_cursor = 0
        self.jt_drawn = 0
        self.jt_dual_drawn = 0
        self.epoch, self.cursor, self.plan = -1, 0, []

    def _pop_subpool(self, sp, seen_sp):
        q = self.queues[sp]
        if self.author_balance_power > 0.0:
            if not q:
                # Hamilton apportionment keeps cumulative draws within <1 of exact N_author^-p rates.
                pool = self.subpools[sp]
                fracs = self._subpool_fracs[sp]
                total_after = sum(self.subpool_counts[sp][i] for i in pool) + len(pool)
                deficits = [
                    (i, max(0.0, total_after * fracs[i] - self.subpool_counts[sp][i]))
                    for i in pool
                ]
                base = {i: int(d) for i, d in deficits}
                rem = len(pool) - sum(base.values())
                if rem > 0:
                    order = sorted(
                        deficits,
                        key=lambda kv: (kv[1] - int(kv[1]), self.rng.random()),
                        reverse=True,
                    )
                    for i, _ in order[:rem]:
                        base[i] += 1
                elif rem < 0:
                    order = sorted(
                        ((i, d) for i, d in deficits if base[i] > 0),
                        key=lambda kv: (kv[1] - int(kv[1]), self.rng.random()),
                    )
                    for i, _ in order[:-rem]:
                        base[i] -= 1
                for i, cnt in base.items():
                    q.extend([i] * cnt)
                self.rng.shuffle(q)
                self.cycles[sp] += 1
            pos = min(range(len(q)), key=lambda j: seen_sp[sp][q[j]])
        else:
            if not q:
                q.extend(
                    sorted(self.subpools[sp], key=lambda i: self.rng.expovariate(self.weights[i]))
                )
                self.cycles[sp] += 1
            pos = min(
                range(len(q)),
                key=lambda j: (seen_sp[sp][q[j]] > 0, self.subpool_counts[sp][q[j]], seen_sp[sp][q[j]]),
            )
        i = q.pop(pos)
        seen_sp[sp][i] += 1
        self.subpool_counts[sp][i] += 1
        self.counts[i] += 1
        return i

    def _random_plan(self, size):
        plan = []
        for _ in range(size // self.microbatch_size):
            mode = self.rng.choice(self.mode_cycle)
            for _ in range(self.microbatch_size):
                index = self.rng.choice(self.pools[mode])
                subpool = mode
                if mode == "JT":
                    dual = self.rows[index]["has_bf"]
                    subpool = "JT_DUAL" if dual else "JT_ONLY"
                    self.jt_drawn += 1
                    self.jt_dual_drawn += int(dual)
                self.counts[index] += 1
                self.subpool_counts[subpool][index] += 1
                plan.append(Draw(index, mode, self.rng.getrandbits(63)))
        self.mb_cursor += size // self.microbatch_size
        return plan

    def begin(self, epoch, size):
        if epoch == self.epoch:
            if size != len(self.plan):
                raise ValueError("cannot resize an existing epoch")
            return
        first_start = self.epoch == -1 and self.cursor == 0 and not self.plan and epoch >= 0
        if (not first_start and epoch != self.epoch + 1) or self.cursor != len(self.plan) or size < 1:
            raise ValueError("finish the current epoch before advancing")
        mb = self.microbatch_size
        if size % mb:
            raise ValueError("epoch draw count must be divisible by microbatch_size")
        if self.sampler_mode == "naive_random":
            self.plan = self._random_plan(size)
            self.epoch, self.cursor = epoch, 0
            return
        seen_sp = {sp: Counter() for sp in SUBPOOLS}
        self.plan = []
        remaining = size
        jt_dual_pool_n = len(self.subpools["JT_DUAL"])
        jt_total_pool_n = len(self.pools["JT"])
        while remaining > 0:
            win_samples = min(self.update_size, remaining)
            win_mbs = win_samples // mb
            mb_counts = quotas(self.mb_cursor, win_mbs, self.mode_cycle)
            self.mb_cursor += win_mbs

            n_bf = mb_counts["BF"] * mb
            n_jt = mb_counts["JT"] * mb
            n_full = mb_counts["FULL"] * mb

            total_jt_after = self.jt_drawn + n_jt
            n_jt_dual = 0
            if n_jt:
                want_dual_after = round(total_jt_after * jt_dual_pool_n / jt_total_pool_n)
                n_jt_dual = max(0, min(n_jt, want_dual_after - self.jt_dual_drawn))
            n_jt_only = n_jt - n_jt_dual
            self.jt_drawn = total_jt_after
            self.jt_dual_drawn += n_jt_dual

            mode_counts = {"BF": n_bf, "JT": n_jt, "FULL": n_full}

            # Sample all indices in the window first (preserving exact legacy RNG order),
            # then compute exact `win_bf_active` from drawn JT/FULL records with `has_bf`.
            bf_items = [
                (self._pop_subpool("BF", seen_sp), self.rng.getrandbits(63))
                for _ in range(n_bf)
            ]
            full_items = [
                (self._pop_subpool("FULL", seen_sp), self.rng.getrandbits(63))
                for _ in range(n_full)
            ]
            jt_tags = ["JT_DUAL"] * n_jt_dual + ["JT_ONLY"] * n_jt_only
            self.rng.shuffle(jt_tags)
            jt_items = [
                (self._pop_subpool(sp, seen_sp), self.rng.getrandbits(63))
                for sp in jt_tags
            ]

            win_bf_active = sum(
                1 for idx, _ in full_items if self.rows[idx]["has_bf"]
            ) + sum(
                1 for idx, _ in jt_items if self.rows[idx]["has_bf"]
            )

            bf_draws = [
                Draw(idx, "BF", draw_seed, n_bf, win_bf_active)
                for idx, draw_seed in bf_items
            ]
            full_draws = [
                Draw(idx, "FULL", draw_seed, n_full, win_bf_active)
                for idx, draw_seed in full_items
            ]
            jt_draws = [
                Draw(idx, "JT", draw_seed, mode_counts["JT"], win_bf_active)
                for idx, draw_seed in jt_items
            ]

            # Interleave mode microbatches randomly within the window while preserving strict
            # FIFO no-replacement cycle order inside every subpool (BF, FULL, JT_DUAL, JT_ONLY).
            mode_queues = {
                "BF": [bf_draws[j : j + mb] for j in range(0, n_bf, mb)],
                "FULL": [full_draws[j : j + mb] for j in range(0, n_full, mb)],
                "JT": [jt_draws[j : j + mb] for j in range(0, n_jt, mb)],
            }
            mb_schedule = (
                ["BF"] * len(mode_queues["BF"])
                + ["FULL"] * len(mode_queues["FULL"])
                + ["JT"] * len(mode_queues["JT"])
            )
            self.rng.shuffle(mb_schedule)
            offsets = {"BF": 0, "FULL": 0, "JT": 0}
            for mode_name in mb_schedule:
                idx_mb = offsets[mode_name]
                offsets[mode_name] = idx_mb + 1
                self.plan.extend(mode_queues[mode_name][idx_mb])
            remaining -= win_samples
        self.epoch, self.cursor = epoch, 0

    def shard(self, rank=0, world=1):
        mb = self.microbatch_size
        block = mb * world
        if not 0 <= rank < world or self.cursor % block or len(self.plan) % block:
            raise ValueError("epoch and cursor must shard into whole microbatches without padding")
        result = []
        for start in range(self.cursor + rank * mb, len(self.plan), block):
            result.extend(self.plan[start : start + mb])
        return result

    def advance(self, global_count):
        if global_count < 1 or self.cursor + global_count > len(self.plan):
            raise ValueError("invalid consumed draw count")
        self.cursor += global_count

    def state_dict(self):
        return deepcopy(
            dict(
                sampler_version=SAMPLER_VERSION,
                identity=self.identity,
                rng=self.rng.getstate(),
                queues=self.queues,
                cycles=dict(self.cycles),
                subpool_counts=self.subpool_counts,
                counts=self.counts,
                mb_cursor=self.mb_cursor,
                jt_drawn=self.jt_drawn,
                jt_dual_drawn=self.jt_dual_drawn,
                epoch=self.epoch,
                cursor=self.cursor,
                plan=[tuple(x) for x in self.plan],
            )
        )

    def load_state_dict(self, state):
        if self.identity != state.get("identity"):
            raise ValueError("sampler manifest, weights, microbatch size or mode cycle changed")
        state = deepcopy(state)
        self.rng.setstate(state["rng"])
        self.queues = state["queues"]
        self.subpool_counts = state["subpool_counts"]
        self.counts = state["counts"]
        self.cycles = Counter(state["cycles"])
        self.mb_cursor = int(state["mb_cursor"])
        self.jt_drawn = int(state["jt_drawn"])
        self.jt_dual_drawn = int(state["jt_dual_drawn"])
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
                min=min((self.counts[i] for i in indices), default=0),
                max=max((self.counts[i] for i in indices), default=0),
                mean=total / max(len(indices), 1),
            )

        def groups(key):
            result = defaultdict(list)
            for i, row in enumerate(self.rows):
                result[row[key]].append(i)
            return {name: summary(ix) for name, ix in result.items()}

        stats = dict(
            epoch=self.epoch,
            modes=dict(Counter(d.mode for d in self.plan)),
            records=summary(range(len(self.rows))),
            repeats=len(self.plan) - len(hits),
            by_pool=groups("pool_type"),
            by_author=groups("calligrapher"),
            cumulative_by_record=dict(zip(self.ids, self.counts)),
        )
        if all("character" in r for r in self.rows):
            char_groups = groups("character")
            stats["by_character_summary"] = dict(
                total_characters=len(char_groups),
                epoch_unique_characters=sum(1 for v in char_groups.values() if v["uses"] > 0),
                cumulative_unique_characters=sum(
                    1 for v in char_groups.values() if v["cumulative_uses"] > 0
                ),
            )
        return stats
