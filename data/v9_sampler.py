"""Four-source deterministic global-window sampler with B0/B1/B2/B2c & two-stage switching."""

from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import itertools
import json
import math
import random
from typing import NamedTuple, Optional, Tuple

from data.v7_sampler import (
    DEFAULT_MODE_CYCLE,
    MODES,
    SUBPOOLS,
    _validate_mode_cycle,
    epoch_draw_count,
    is_mode_eligible,
    quotas,
)

SOURCES = ("cp", "font", "bcss", "mmh")
SOURCE_ORDER = {s: i for i, s in enumerate(SOURCES)}
V9_SAMPLER_VERSION = 1

TASK_TO_MASK_KIND = {
    "BF": "bf_stage",
    "JT": "jt_comp",
    "FULL": "full",
    "PATCH": "patch",
    "STROKE": "stroke",
    "REGION": "region",
}


class V9Draw(NamedTuple):
    source: str
    index: int
    mode: str
    seed: int
    win_mode_count: int = 0
    win_bf_active_count: int = 0
    ref_index: Optional[int] = None
    ref_id: Optional[str] = None
    task: str = ""
    mask_kind: str = ""
    source_weight: float = 1.0
    source_share: float = 1.0
    win_source_mode_count: int = 0
    group_id: Optional[str] = None
    draw_id: Optional[str] = None
    mask_ids: Tuple[int, ...] = ()


def parse_source_ratios(spec):
    """Parse 4-source ratios (cp, font, bcss, mmh) from None, str, sequence, or dict."""
    if spec is None:
        return (1.0, 0.0, 0.0, 0.0)
    if isinstance(spec, str):
        parts = [p.strip() for p in spec.split(",") if p.strip()]
        if len(parts) != 4:
            raise ValueError(f"Expected 4 comma-separated source ratios (cp,font,bcss,mmh), got {spec!r}")
        vals = [float(p) for p in parts]
    elif isinstance(spec, dict):
        unknown = set(spec) - set(SOURCES)
        if unknown:
            raise ValueError(f"Unknown source names in ratios: {sorted(unknown)}")
        vals = [float(spec.get(s, 0.0)) for s in SOURCES]
    else:
        vals = [float(x) for x in spec]
        if len(vals) != 4:
            raise ValueError(f"Expected 4 source ratios (cp,font,bcss,mmh), got {len(vals)}")
    if any(not math.isfinite(v) or v < 0.0 for v in vals):
        raise ValueError(f"Source ratios must be finite and non-negative: {vals}")
    total = math.fsum(vals)
    if math.isclose(total, 100.0, rel_tol=1e-4, abs_tol=1e-4):
        vals = [v / 100.0 for v in vals]
        total = math.fsum(vals)
    if not math.isclose(total, 1.0, rel_tol=1e-4, abs_tol=1e-4):
        raise ValueError(f"Source ratios must sum to 1.0 (or 100), got sum={total} from {vals}")
    return tuple(v / total for v in vals)


def build_cross_author_combos(cp_records, *, allow_jt_only_full=False):
    """Pre-build A5 same-character cross-author combinations for B2/B2c.

    Each unordered combination `(author_a, author_b, char_1, char_2)` satisfies:
      - `author_a != author_b`, `char_1 != char_2`
      - Inside each author, there is at least one shared `pool_type` containing both
        `char_1` and `char_2` (different authors may use different `pool_type`s).
    Matches Appendix A counts on no_leak_116: 1,015 (B1) and 740 (B0).
    """
    by_author_char_pool = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for idx, rec in enumerate(cp_records):
        if not is_mode_eligible(rec, "FULL", allow_jt_only_full=allow_jt_only_full):
            continue
        author = rec["calligrapher"]
        char = rec["character"]
        pool_type = rec["pool_type"]
        by_author_char_pool[author][char][pool_type].append(idx)

    # Sort every scan list deterministically by record_id.
    for author in by_author_char_pool:
        for char in by_author_char_pool[author]:
            for pt in by_author_char_pool[author][char]:
                by_author_char_pool[author][char][pt].sort(
                    key=lambda i: cp_records[i]["record_id"]
                )

    authors = sorted(by_author_char_pool)
    unordered_combos = []
    by_target_char = defaultdict(list)
    for a, b in itertools.combinations(authors, 2):
        shared_chars = sorted(by_author_char_pool[a].keys() & by_author_char_pool[b].keys())
        for c1, c2 in itertools.combinations(shared_chars, 2):
            pools_a = sorted(
                by_author_char_pool[a][c1].keys() & by_author_char_pool[a][c2].keys()
            )
            pools_b = sorted(
                by_author_char_pool[b][c1].keys() & by_author_char_pool[b][c2].keys()
            )
            if not pools_a or not pools_b:
                continue
            unordered_combos.append((a, b, c1, c2, tuple(pools_a), tuple(pools_b)))
            # Directed: (author_a, author_b, ref_char, target_char, pools_a, pools_b)
            by_target_char[c1].append((a, b, c2, c1, tuple(pools_a), tuple(pools_b)))
            by_target_char[c2].append((a, b, c1, c2, tuple(pools_a), tuple(pools_b)))

    for ch in by_target_char:
        by_target_char[ch].sort()

    return {
        "unordered_count": len(unordered_combos),
        "unordered_combos": unordered_combos,
        "by_target_char": dict(sorted(by_target_char.items())),
        "scans": {
            (a, pt, ch): list(idxs)
            for a, cmap in by_author_char_pool.items()
            for ch, pmap in cmap.items()
            for pt, idxs in pmap.items()
        },
    }


def _distinct_ref_candidates(records, target_idx, pool):
    tgt = records[target_idx]
    t_char = tgt.get("character")
    t_orig = tgt.get("original_path")
    t_md5 = tgt.get("original_md5")
    return [
        i
        for i in pool
        if i != target_idx
        and (t_char is None or records[i].get("character") != t_char)
        and (t_orig is None or records[i].get("original_path") != t_orig)
        and (t_md5 is None or records[i].get("original_md5") != t_md5)
    ]


class V9MultiSourceSampler:
    """Global-window deterministic multi-source sampler supporting B0/B1/B2/B2c, R1/R2,
    M0/M-BCSS/M-MMH/M-ref, and seamless Stage-1 -> Stage-2 switching with exact resumption."""

    def __init__(
        self,
        cp_records,
        cp_weights,
        *,
        font_records=None,
        bcss_records=None,
        mmh_records=None,
        seed=0,
        mode_cycle=DEFAULT_MODE_CYCLE,
        microbatch_size=2,
        update_size=64,
        author_balance_power=0.0,
        allow_jt_only_full=False,
        full_author_quota_from_b0=False,
        pair_mode="standard",
        b2_group_fraction=0.25,
        source_ratios=(1.0, 0.0, 0.0, 0.0),
        font_patch_fraction=0.5,
        stage2_start_epoch=-1,
        stage2_source_ratios=None,
        stage2_mode_cycle=None,
        no_self_pair=True,
    ):
        self.cp_rows = list(cp_records)
        self.cp_ids = [r["record_id"] for r in self.cp_rows]
        if len(set(self.cp_ids)) != len(self.cp_rows):
            raise ValueError("duplicate record_id in CP manifest")
        self.cp_weights = list(map(float, cp_weights))
        if len(self.cp_weights) != len(self.cp_rows) or not all(
            math.isfinite(w) and w > 0 for w in self.cp_weights
        ):
            raise ValueError("one positive finite sampling weight is required per CP record")

        self.font_rows = list(font_records or [])
        self.bcss_rows = list(bcss_records or [])
        self.mmh_rows = list(mmh_records or [])

        self.author_balance_power = float(author_balance_power)
        if not math.isfinite(self.author_balance_power) or self.author_balance_power < 0.0:
            raise ValueError("author_balance_power must be finite and non-negative")
        if microbatch_size < 1 or update_size < 1 or update_size % microbatch_size:
            raise ValueError("update_size must be a positive multiple of microbatch_size")
        self.microbatch_size = int(microbatch_size)
        self.update_size = int(update_size)
        self.stage1_mode_cycle = _validate_mode_cycle(mode_cycle)
        self.stage1_cp_mode_ratios = {
            m: self.stage1_mode_cycle.count(m) / len(self.stage1_mode_cycle) for m in MODES
        }
        self.stage2_mode_cycle = (
            _validate_mode_cycle(stage2_mode_cycle)
            if stage2_mode_cycle is not None
            else None
        )
        self.stage2_cp_mode_ratios = (
            {m: self.stage2_mode_cycle.count(m) / len(self.stage2_mode_cycle) for m in MODES}
            if self.stage2_mode_cycle is not None
            else dict(self.stage1_cp_mode_ratios)
        )
        self.mode_cycle = self.stage1_mode_cycle
        self.cp_mode_ratios = dict(self.stage1_cp_mode_ratios)
        self.allow_jt_only_full = bool(allow_jt_only_full)
        self.full_author_quota_from_b0 = bool(full_author_quota_from_b0)
        if self.full_author_quota_from_b0:
            if not self.allow_jt_only_full:
                raise ValueError("full_author_quota_from_b0=True requires allow_jt_only_full=True")
            if self.author_balance_power > 0.0:
                raise ValueError(
                    "full_author_quota_from_b0=True cannot be combined with author_balance_power > 0"
                )
        if pair_mode not in ("standard", "b2", "b2c"):
            raise ValueError(f"unknown pair_mode: {pair_mode}")
        self.pair_mode = pair_mode
        self.b2_group_fraction = float(b2_group_fraction)
        if not (0.0 <= self.b2_group_fraction <= 1.0):
            raise ValueError("b2_group_fraction must be in [0, 1]")
        self.font_patch_fraction = float(font_patch_fraction)
        if not (0.0 <= self.font_patch_fraction <= 1.0):
            raise ValueError("font_patch_fraction must be in [0, 1]")
        self.no_self_pair = bool(no_self_pair)

        self.stage1_ratios = parse_source_ratios(source_ratios)
        self.stage2_start_epoch = int(stage2_start_epoch)
        if self.stage2_mode_cycle is not None and self.stage2_start_epoch < 0:
            raise ValueError("stage2_mode_cycle requires stage2_start_epoch >= 0")
        self.stage2_ratios = (
            parse_source_ratios(stage2_source_ratios)
            if stage2_source_ratios is not None
            else self.stage1_ratios
        )
        if self.stage2_start_epoch >= 0 and stage2_source_ratios is None:
            self.stage2_ratios = self.stage1_ratios

        # Validate non-empty pools for every source with positive ratio in either stage.
        all_needed = {
            s: max(self.stage1_ratios[i], self.stage2_ratios[i] if self.stage2_start_epoch >= 0 else 0.0)
            for i, s in enumerate(SOURCES)
        }

        # --- CP pools & reference index ---
        self.cp_pools = {
            m: [
                i
                for i, r in enumerate(self.cp_rows)
                if is_mode_eligible(r, m, allow_jt_only_full=self.allow_jt_only_full)
            ]
            for m in MODES
        }
        needed_cp_modes = set(self.stage1_mode_cycle)
        if self.stage2_start_epoch >= 0 and self.stage2_mode_cycle is not None and self.stage2_ratios[0] > 0.0:
            needed_cp_modes |= set(self.stage2_mode_cycle)
        if all_needed["cp"] > 0.0 and not all(self.cp_pools[m] for m in needed_cp_modes):
            raise ValueError("every CP mode in mode_cycle needs a non-empty pool")
        self.cp_subpools = {
            "BF": list(self.cp_pools["BF"]),
            "FULL": list(self.cp_pools["FULL"]),
            "JT_DUAL": [i for i in self.cp_pools["JT"] if self.cp_rows[i]["has_bf"]],
            "JT_ONLY": [i for i in self.cp_pools["JT"] if not self.cp_rows[i]["has_bf"]],
        }
        self.cp_ref_pools = defaultdict(list)
        for i, r in enumerate(self.cp_rows):
            self.cp_ref_pools[(r["calligrapher"], r["pool_type"])].append(i)

        self._cp_subpool_fracs = {}
        if self.author_balance_power > 0.0:
            for sp, pool in self.cp_subpools.items():
                if not pool:
                    self._cp_subpool_fracs[sp] = {}
                    continue
                ac = Counter(self.cp_rows[i]["calligrapher"] for i in pool)
                raw = {
                    i: (1.0 / ac[self.cp_rows[i]["calligrapher"]]) ** self.author_balance_power
                    for i in pool
                }
                total = math.fsum(raw.values())
                self._cp_subpool_fracs[sp] = {i: w / total for i, w in raw.items()}

        # --- B1-balanced: B0 author proportions on FULL subpool only, uniform over all B1 chars ---
        self._full_b0_authors = []
        self._full_b0_author_order = {}
        self._full_b0_author_fracs = {}
        self._full_b0_author_chars = {}
        self._full_b0_author_char_scans = {}
        if self.full_author_quota_from_b0:
            b0_counts = Counter(
                self.cp_rows[i]["calligrapher"]
                for i in range(len(self.cp_rows))
                if self.cp_rows[i]["has_bf"]
            )
            b0_total = sum(b0_counts.values())
            if b0_total <= 0:
                raise ValueError("full_author_quota_from_b0=True requires at least one has_bf CP record")
            self._full_b0_authors = sorted(b0_counts)
            self._full_b0_author_order = {a: idx for idx, a in enumerate(self._full_b0_authors)}
            self._full_b0_author_fracs = {a: b0_counts[a] / b0_total for a in self._full_b0_authors}
            by_a_c = defaultdict(lambda: defaultdict(list))
            for i in self.cp_subpools["FULL"]:
                r = self.cp_rows[i]
                ch = r.get("character", r["record_id"])
                by_a_c[r["calligrapher"]][ch].append(i)
            for a in self._full_b0_authors:
                chars_sorted = sorted(by_a_c[a])
                if not chars_sorted:
                    raise ValueError(f"Author {a!r} has has_bf scans but empty FULL pool")
                self._full_b0_author_chars[a] = chars_sorted
                for ch in chars_sorted:
                    self._full_b0_author_char_scans[(a, ch)] = sorted(
                        by_a_c[a][ch], key=lambda idx: self.cp_rows[idx]["record_id"]
                    )

        # --- B2 / B2c cross-author combo index ---
        self.b2_index = None
        if self.pair_mode in ("b2", "b2c") and self.b2_group_fraction > 0.0:
            self.b2_index = build_cross_author_combos(
                self.cp_rows, allow_jt_only_full=self.allow_jt_only_full
            )
            if self.b2_index["unordered_count"] == 0:
                raise ValueError("pair_mode b2/b2c requested but no eligible cross-author combos exist")

        # --- FONT pools (balanced by style_id / font_id) ---
        self.font_target_by_style = defaultdict(list)
        self.font_ref_by_style = defaultdict(list)
        for i, r in enumerate(self.font_rows):
            fid = r.get("style_id")
            if fid is None:
                continue
            if r.get("ref_eligible", True):
                self.font_ref_by_style[fid].append(i)
            if r.get("target_eligible", True):
                self.font_target_by_style[fid].append(i)
        # Keep only fonts with at least one target that has a distinct-character reference.
        self.font_styles = []
        for fid in sorted(self.font_target_by_style):
            refs = self.font_ref_by_style.get(fid, [])
            ref_chars = {self.font_rows[j].get("character") for j in refs}
            valid_targets = [
                i
                for i in self.font_target_by_style[fid]
                if len(ref_chars - {self.font_rows[i].get("character")}) >= 1
            ]
            if valid_targets:
                self.font_target_by_style[fid] = valid_targets
                self.font_styles.append(fid)
        if all_needed["font"] > 0.0 and not self.font_styles:
            raise ValueError("FONT ratio > 0 but no eligible multi-character fonts available")

        # --- BCSS pool ---
        self.bcss_targets = [
            i for i, r in enumerate(self.bcss_rows) if r.get("target_eligible", True)
        ]
        if all_needed["bcss"] > 0.0 and not self.bcss_targets:
            raise ValueError("BCSS ratio > 0 but no target-eligible BCSS records available")

        # --- MMH pools ---
        self.mmh_targets = [
            i for i, r in enumerate(self.mmh_rows) if r.get("target_eligible", True)
        ]
        self.mmh_refs = [
            i for i, r in enumerate(self.mmh_rows) if r.get("ref_eligible", True)
        ]
        if all_needed["mmh"] > 0.0:
            if not self.mmh_targets or len({self.mmh_rows[j].get("character") for j in self.mmh_refs}) < 2:
                raise ValueError("MMH ratio > 0 but insufficient MMH target/reference pool")

        # Base identity (excludes stage2_* overrides so M0 -> M1 can fork cleanly from ep49!).
        base_sig = dict(
            v9_sampler_version=V9_SAMPLER_VERSION,
            mode_cycle=list(self.mode_cycle),
            microbatch_size=self.microbatch_size,
            update_size=self.update_size,
            author_balance_power=self.author_balance_power,
            allow_jt_only_full=self.allow_jt_only_full,
            pair_mode=self.pair_mode,
            b2_group_fraction=self.b2_group_fraction,
            stage1_ratios=[round(x, 8) for x in self.stage1_ratios],
            font_patch_fraction=round(self.font_patch_fraction, 8),
            cp_records=[
                (r["record_id"], r["pool_type"], r["calligrapher"], r["has_bf"], r["has_jt"], w)
                for r, w in zip(self.cp_rows, self.cp_weights)
            ],
            font_ids=[r["record_id"] for r in self.font_rows],
            bcss_ids=[r["record_id"] for r in self.bcss_rows],
            mmh_ids=[r["record_id"] for r in self.mmh_rows],
        )
        if self.full_author_quota_from_b0:
            base_sig["full_author_quota_from_b0"] = True
        full_sig = dict(
            **base_sig,
            stage2_start_epoch=self.stage2_start_epoch,
            stage2_ratios=[round(x, 8) for x in self.stage2_ratios],
        )
        if self.stage2_mode_cycle is not None:
            full_sig["stage2_mode_cycle"] = list(self.stage2_mode_cycle)
        self.base_identity = hashlib.sha256(json.dumps(base_sig).encode()).hexdigest()
        self.identity = hashlib.sha256(json.dumps(full_sig).encode()).hexdigest()

        # Mutable RNG and queue state
        self.rng = random.Random(seed)
        self.b2c_rng = random.Random(int(seed) + 104729)
        self.active_stage = 1
        self.stage_mbs_total = 0
        self.stage_alloc = {s: 0 for s in SOURCES}

        self.cp_queues = {sp: [] for sp in SUBPOOLS}
        self.cp_cycles = Counter()
        self.cp_subpool_counts = {sp: [0] * len(self.cp_rows) for sp in SUBPOOLS}
        self.cp_counts = [0] * len(self.cp_rows)
        self.cp_mb_cursor = 0
        self.jt_drawn = 0
        self.jt_dual_drawn = 0

        self.full_b0_total_drawn = 0
        self.full_b0_author_drawn = {a: 0 for a in self._full_b0_authors}
        self.full_b0_author_char_queues = {}
        self.full_b0_author_scan_queues = {}

        self.b2_full_seen = 0
        self.b2_grouped_allocated = 0
        self.b2_char_queue = []
        self.b2_combo_queues = {}
        self.b2_scan_queues = {}

        self.font_mbs_total = 0
        self.font_patch_mbs = 0
        self.font_order = []
        self.font_char_queues = {}
        self.font_counts = [0] * len(self.font_rows)

        self.bcss_queue = []
        self.bcss_counts = [0] * len(self.bcss_rows)

        self.mmh_queue = []
        self.mmh_counts = [0] * len(self.mmh_rows)

        self.source_counts = Counter()
        self.source_task_counts = Counter()
        self.global_update_id = 0
        self.epoch = -1
        self.cursor = 0
        self.plan = []
        self.last_epoch_reunion_stats = {
            "pair_mode": self.pair_mode,
            "n_groups": 0,
            "reunited_groups": 0,
            "reunion_rate": 0.0,
        }

    # --- CP helpers ---
    def _pop_cp_subpool(self, sp, seen_sp):
        if sp == "FULL" and self.full_author_quota_from_b0:
            self.full_b0_total_drawn += 1
            author = max(
                self._full_b0_authors,
                key=lambda a: (
                    self.full_b0_total_drawn * self._full_b0_author_fracs[a]
                    - self.full_b0_author_drawn[a],
                    -self._full_b0_author_order[a],
                ),
            )
            self.full_b0_author_drawn[author] += 1
            cq = self.full_b0_author_char_queues.get(author)
            if not cq:
                cq = list(self._full_b0_author_chars[author])
                self.rng.shuffle(cq)
                self.full_b0_author_char_queues[author] = cq
            ch = cq.pop()
            skey = f"{author}|{ch}"
            sq = self.full_b0_author_scan_queues.get(skey)
            if not sq:
                sq = list(self._full_b0_author_char_scans[(author, ch)])
                self.rng.shuffle(sq)
                self.full_b0_author_scan_queues[skey] = sq
            i = sq.pop()
            seen_sp[sp][i] += 1
            self.cp_subpool_counts[sp][i] += 1
            self.cp_counts[i] += 1
            return i
        q = self.cp_queues[sp]
        if self.author_balance_power > 0.0:
            if not q:
                pool = self.cp_subpools[sp]
                fracs = self._cp_subpool_fracs[sp]
                total_after = sum(self.cp_subpool_counts[sp][i] for i in pool) + len(pool)
                deficits = [
                    (i, max(0.0, total_after * fracs[i] - self.cp_subpool_counts[sp][i]))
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
                self.cp_cycles[sp] += 1
            pos = min(range(len(q)), key=lambda j: seen_sp[sp][q[j]])
        else:
            if not q:
                q.extend(
                    sorted(self.cp_subpools[sp], key=lambda i: self.rng.expovariate(self.cp_weights[i]))
                )
                self.cp_cycles[sp] += 1
            pos = min(
                range(len(q)),
                key=lambda j: (seen_sp[sp][q[j]] > 0, self.cp_subpool_counts[sp][q[j]], seen_sp[sp][q[j]]),
            )
        i = q.pop(pos)
        seen_sp[sp][i] += 1
        self.cp_subpool_counts[sp][i] += 1
        self.cp_counts[i] += 1
        return i

    def _pick_cp_ref(self, target_idx):
        rec = self.cp_rows[target_idx]
        pool = self.cp_ref_pools[(rec["calligrapher"], rec["pool_type"])]
        if self.no_self_pair:
            cands = _distinct_ref_candidates(self.cp_rows, target_idx, pool)
            if not cands:
                raise RuntimeError(
                    f"No eligible distinct-character CP reference for {rec['record_id']}"
                )
            ref_idx = self.rng.choice(cands)
        else:
            ref_idx = self.rng.choice(pool)
        return ref_idx, self.cp_rows[ref_idx]["record_id"]

    def _pop_b2_scan(self, author, pt, char):
        key = f"{author}|{pt}|{char}"
        q = self.b2_scan_queues.get(key)
        if not q:
            q = list(self.b2_index["scans"][(author, pt, char)])
            self.rng.shuffle(q)
            self.b2_scan_queues[key] = q
        return q.pop()

    def _pop_b2_group(self):
        if not self.b2_char_queue:
            self.b2_char_queue = list(self.b2_index["by_target_char"].keys())
            self.rng.shuffle(self.b2_char_queue)
        target_char = self.b2_char_queue.pop()
        cq = self.b2_combo_queues.get(target_char)
        if not cq:
            cq = list(self.b2_index["by_target_char"][target_char])
            self.rng.shuffle(cq)
            self.b2_combo_queues[target_char] = cq
        author_a, author_b, ref_char, tgt_char, pools_a, pools_b = cq.pop()
        pt_a = self.rng.choice(pools_a)
        pt_b = self.rng.choice(pools_b)
        tgt_a = self._pop_b2_scan(author_a, pt_a, tgt_char)
        ref_a = self._pop_b2_scan(author_a, pt_a, ref_char)
        tgt_b = self._pop_b2_scan(author_b, pt_b, tgt_char)
        ref_b = self._pop_b2_scan(author_b, pt_b, ref_char)
        for idx in (tgt_a, tgt_b):
            self.cp_subpool_counts["FULL"][idx] += 1
            self.cp_counts[idx] += 1
        return (
            (tgt_a, ref_a, self.cp_rows[ref_a]["record_id"]),
            (tgt_b, ref_b, self.cp_rows[ref_b]["record_id"]),
        )

    # --- External source helpers ---
    def _pop_font_draw(self):
        if not self.font_order:
            self.font_order = list(self.font_styles)
            self.rng.shuffle(self.font_order)
        fid = self.font_order.pop()
        q = self.font_char_queues.get(fid)
        if not q:
            q = list(self.font_target_by_style[fid])
            self.rng.shuffle(q)
            self.font_char_queues[fid] = q
        tgt_idx = q.pop()
        refs = self.font_ref_by_style[fid]
        cands = _distinct_ref_candidates(self.font_rows, tgt_idx, refs)
        if not cands:
            raise RuntimeError(
                f"No distinct-character FONT reference for {self.font_rows[tgt_idx]['record_id']}"
            )
        ref_idx = self.rng.choice(cands)
        self.font_counts[tgt_idx] += 1
        return tgt_idx, ref_idx, self.font_rows[ref_idx]["record_id"]

    def _pop_bcss_draw(self):
        if not self.bcss_queue:
            self.bcss_queue = list(self.bcss_targets)
            self.rng.shuffle(self.bcss_queue)
        idx = self.bcss_queue.pop()
        self.bcss_counts[idx] += 1
        rec = self.bcss_rows[idx]
        allowed = [str(t).upper() for t in rec.get("allowed_tasks", ("STROKE",))]
        valid = [t for t in allowed if t in ("STROKE", "REGION")]
        if not valid:
            valid = ["REGION"]
        task = valid[0] if len(valid) == 1 else self.rng.choice(valid)
        return idx, task

    def _pop_mmh_draw(self):
        if not self.mmh_queue:
            self.mmh_queue = list(self.mmh_targets)
            self.rng.shuffle(self.mmh_queue)
        idx = self.mmh_queue.pop()
        tgt_char = self.mmh_rows[idx].get("character")
        # Fast rejection sample before fallback linear scan.
        ref_idx = None
        for _ in range(16):
            cand = self.rng.choice(self.mmh_refs)
            if cand != idx and self.mmh_rows[cand].get("character") != tgt_char:
                ref_idx = cand
                break
        if ref_idx is None:
            cands = _distinct_ref_candidates(self.mmh_rows, idx, self.mmh_refs)
            if not cands:
                raise RuntimeError(
                    f"No distinct-character MMH reference for {self.mmh_rows[idx]['record_id']}"
                )
            ref_idx = self.rng.choice(cands)
        self.mmh_counts[idx] += 1
        return idx, ref_idx, self.mmh_rows[ref_idx]["record_id"]

    # --- Quota allocator ---
    def _allocate_source_mbs(self, win_mbs, ratios):
        active = [s for i, s in enumerate(SOURCES) if ratios[i] > 0.0]
        if not active:
            raise ValueError("No active source has positive ratio")
        self.stage_mbs_total += win_mbs
        deficits = {
            s: self.stage_mbs_total * ratios[SOURCE_ORDER[s]] - self.stage_alloc[s]
            for s in active
        }
        alloc = {s: 0 for s in SOURCES}
        for s in active:
            alloc[s] = max(0, int(math.floor(deficits[s])))
        used = sum(alloc.values())
        while used < win_mbs:
            best = max(active, key=lambda s: (deficits[s] - alloc[s], -SOURCE_ORDER[s]))
            alloc[best] += 1
            used += 1
        while used > win_mbs:
            pos_active = [s for s in active if alloc[s] > 0]
            worst = min(pos_active, key=lambda s: (deficits[s] - alloc[s], SOURCE_ORDER[s]))
            alloc[worst] -= 1
            used -= 1
        for s in active:
            self.stage_alloc[s] += alloc[s]
        return alloc

    def _scatter_b2c_windows(self, raw_windows):
        """Move CP FULL draws across update windows so B2 group members never co-occur in
        the same update, while preserving each window's exact CP FULL capacity and the
        epoch's exact multiset of `(index, ref_index, ref_id, mode, seed, group_id)`."""
        n_win = len(raw_windows)
        if n_win < 2:
            return
        caps = [len(w["cp_full"]) for w in raw_windows]
        all_full = [item for w in raw_windows for item in w["cp_full"]]
        if not all_full:
            return
        groups = defaultdict(list)
        regular = []
        for item in all_full:
            gid = item["group_id"]
            if gid is not None:
                groups[gid].append(item)
            else:
                regular.append(item)
        if not groups:
            return

        group_list = list(groups.items())
        self.b2c_rng.shuffle(group_list)
        self.b2c_rng.shuffle(regular)

        rem = list(caps)
        assigned = [[] for _ in range(n_win)]
        placed_gids = [set() for _ in range(n_win)]

        for gid, members in group_list:
            # Prefer distinct windows with largest remaining capacity (randomized tie-break).
            order = list(range(n_win))
            self.b2c_rng.shuffle(order)
            order.sort(key=lambda w: rem[w], reverse=True)
            chosen_wins = []
            for m in members:
                picked = None
                for w in order:
                    if rem[w] > 0 and gid not in placed_gids[w]:
                        picked = w
                        break
                if picked is None:
                    # Fallback only if degenerate tiny epoch makes disjoint placement impossible.
                    for w in order:
                        if rem[w] > 0:
                            picked = w
                            break
                assigned[picked].append(m)
                placed_gids[picked].add(gid)
                rem[picked] -= 1
                chosen_wins.append(picked)
                order.sort(key=lambda w: rem[w], reverse=True)

        reg_iter = iter(regular)
        for w in range(n_win):
            while rem[w] > 0:
                assigned[w].append(next(reg_iter))
                rem[w] -= 1
            raw_windows[w]["cp_full"] = assigned[w]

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

        # Handle Stage 1 -> Stage 2 transition cleanly at stage2_start_epoch.
        in_stage2 = self.stage2_start_epoch >= 0 and epoch >= self.stage2_start_epoch
        if in_stage2:
            if self.active_stage != 2:
                self.active_stage = 2
                # Hard reset stage accumulators so stage-1 MMH remainders NEVER carry over.
                self.stage_mbs_total = 0
                self.stage_alloc = {s: 0 for s in SOURCES}
                if self.stage2_mode_cycle is not None:
                    # Recompute stage-2 CP task cycle & 25% B2 cross-author quotas cleanly.
                    self.cp_mb_cursor = 0
                    self.b2_full_seen = 0
                    self.b2_grouped_allocated = 0
            ratios = self.stage2_ratios
            active_mode_cycle = (
                self.stage2_mode_cycle if self.stage2_mode_cycle is not None else self.stage1_mode_cycle
            )
            active_cp_mode_ratios = (
                self.stage2_cp_mode_ratios
                if self.stage2_mode_cycle is not None
                else self.stage1_cp_mode_ratios
            )
        else:
            ratios = self.stage1_ratios
            active_mode_cycle = self.stage1_mode_cycle
            active_cp_mode_ratios = self.stage1_cp_mode_ratios

        seen_sp = {sp: Counter() for sp in SUBPOOLS}
        jt_dual_pool_n = len(self.cp_subpools["JT_DUAL"])
        jt_total_pool_n = len(self.cp_pools["JT"])

        raw_windows = []
        remaining = size
        while remaining > 0:
            win_samples = min(self.update_size, remaining)
            win_mbs = win_samples // mb
            update_id = self.global_update_id
            self.global_update_id += 1

            alloc = self._allocate_source_mbs(win_mbs, ratios)
            n_cp_mbs = alloc["cp"]
            n_font_mbs = alloc["font"]
            n_bcss_mbs = alloc["bcss"]
            n_mmh_mbs = alloc["mmh"]

            # --- CP draws ---
            cp_bf, cp_jt, cp_full = [], [], []
            if n_cp_mbs > 0:
                mb_counts = quotas(self.cp_mb_cursor, n_cp_mbs, active_mode_cycle)
                self.cp_mb_cursor += n_cp_mbs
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

                for _ in range(n_bf):
                    idx = self._pop_cp_subpool("BF", seen_sp)
                    cp_bf.append(
                        dict(
                            source="cp",
                            index=idx,
                            mode="BF",
                            task="BF",
                            mask_kind="bf_stage",
                            seed=self.rng.getrandbits(63),
                            ref_index=None,
                            ref_id=None,
                            group_id=None,
                        )
                    )

                n_grouped = 0
                if (
                    self.pair_mode in ("b2", "b2c")
                    and self.b2_group_fraction > 0.0
                    and n_full >= 2
                ):
                    self.b2_full_seen += n_full
                    want_grouped = int(round(self.b2_full_seen * self.b2_group_fraction / 2.0)) * 2
                    n_grouped = max(0, min((n_full // 2) * 2, want_grouped - self.b2_grouped_allocated))
                    self.b2_grouped_allocated += n_grouped
                    for g in range(n_grouped // 2):
                        gid = f"b2:e{epoch:03d}:u{update_id:05d}:g{g:02d}"
                        (idx_a, ref_a, ref_id_a), (idx_b, ref_b, ref_id_b) = self._pop_b2_group()
                        for idx_m, ref_m, ref_id_m in (
                            (idx_a, ref_a, ref_id_a),
                            (idx_b, ref_b, ref_id_b),
                        ):
                            cp_full.append(
                                dict(
                                    source="cp",
                                    index=idx_m,
                                    mode="FULL",
                                    task="FULL",
                                    mask_kind="full",
                                    seed=self.rng.getrandbits(63),
                                    ref_index=ref_m,
                                    ref_id=ref_id_m,
                                    group_id=gid,
                                )
                            )
                for _ in range(n_full - n_grouped):
                    idx = self._pop_cp_subpool("FULL", seen_sp)
                    ref_idx, ref_id = (
                        self._pick_cp_ref(idx)
                        if self.pair_mode in ("b2", "b2c")
                        else (None, None)
                    )
                    cp_full.append(
                        dict(
                            source="cp",
                            index=idx,
                            mode="FULL",
                            task="FULL",
                            mask_kind="full",
                            seed=self.rng.getrandbits(63),
                            ref_index=ref_idx,
                            ref_id=ref_id,
                            group_id=None,
                        )
                    )

                jt_tags = ["JT_DUAL"] * n_jt_dual + ["JT_ONLY"] * n_jt_only
                self.rng.shuffle(jt_tags)
                for sp in jt_tags:
                    idx = self._pop_cp_subpool(sp, seen_sp)
                    cp_jt.append(
                        dict(
                            source="cp",
                            index=idx,
                            mode="JT",
                            task="JT",
                            mask_kind="jt_comp",
                            seed=self.rng.getrandbits(63),
                            ref_index=None,
                            ref_id=None,
                            group_id=None,
                        )
                    )

            # --- FONT draws ---
            font_full, font_patch = [], []
            if n_font_mbs > 0:
                total_fmbs_after = self.font_mbs_total + n_font_mbs
                want_patch_after = round(total_fmbs_after * self.font_patch_fraction)
                n_patch_mbs = max(0, min(n_font_mbs, want_patch_after - self.font_patch_mbs))
                n_full_mbs = n_font_mbs - n_patch_mbs
                self.font_mbs_total = total_fmbs_after
                self.font_patch_mbs += n_patch_mbs

                for _ in range(n_full_mbs * mb):
                    idx, ref_idx, ref_id = self._pop_font_draw()
                    font_full.append(
                        dict(
                            source="font",
                            index=idx,
                            mode="FULL",
                            task="FULL",
                            mask_kind="full",
                            seed=self.rng.getrandbits(63),
                            ref_index=ref_idx,
                            ref_id=ref_id,
                            group_id=None,
                        )
                    )
                for _ in range(n_patch_mbs * mb):
                    idx, ref_idx, ref_id = self._pop_font_draw()
                    font_patch.append(
                        dict(
                            source="font",
                            index=idx,
                            mode="PATCH",
                            task="PATCH",
                            mask_kind="patch",
                            seed=self.rng.getrandbits(63),
                            ref_index=ref_idx,
                            ref_id=ref_id,
                            group_id=None,
                        )
                    )

            # --- BCSS draws ---
            bcss_draws = []
            for _ in range(n_bcss_mbs * mb):
                idx, task = self._pop_bcss_draw()
                bcss_draws.append(
                    dict(
                        source="bcss",
                        index=idx,
                        mode=task,
                        task=task,
                        mask_kind=TASK_TO_MASK_KIND[task],
                        seed=self.rng.getrandbits(63),
                        ref_index=None,
                        ref_id=None,
                        group_id=None,
                    )
                )

            # --- MMH draws ---
            mmh_draws = []
            for _ in range(n_mmh_mbs * mb):
                idx, ref_idx, ref_id = self._pop_mmh_draw()
                mmh_draws.append(
                    dict(
                        source="mmh",
                        index=idx,
                        mode="STROKE",
                        task="STROKE",
                        mask_kind="stroke",
                        seed=self.rng.getrandbits(63),
                        ref_index=ref_idx,
                        ref_id=ref_id,
                        group_id=None,
                    )
                )

            raw_windows.append(
                dict(
                    update_id=update_id,
                    win_samples=win_samples,
                    cp_bf=cp_bf,
                    cp_jt=cp_jt,
                    cp_full=cp_full,
                    font_full=font_full,
                    font_patch=font_patch,
                    bcss=bcss_draws,
                    mmh=mmh_draws,
                )
            )
            remaining -= win_samples

        # B2c: scatter CP FULL group members across distinct update windows!
        if self.pair_mode == "b2c":
            self._scatter_b2c_windows(raw_windows)

        # Finalize each window with exact `win_bf_active_count`, `source_share`,
        # `source_weight`, `win_source_mode_count`, and homogeneous microbatches.
        plan = []
        group_windows = defaultdict(list)
        for win in raw_windows:
            w_n = win["win_samples"]
            update_id = win["update_id"]
            cp_bf, cp_jt, cp_full = win["cp_bf"], win["cp_jt"], win["cp_full"]
            font_full, font_patch = win["font_full"], win["font_patch"]
            bcss_list, mmh_list = win["bcss"], win["mmh"]

            n_cp = len(cp_bf) + len(cp_jt) + len(cp_full)
            n_font = len(font_full) + len(font_patch)
            n_bcss = len(bcss_list)
            n_mmh = len(mmh_list)
            assert n_cp + n_font + n_bcss + n_mmh == w_n

            # Exact CP active Local BF count: CP JT/FULL records with has_bf=True.
            win_bf_active = sum(
                1 for item in cp_full if self.cp_rows[item["index"]]["has_bf"]
            ) + sum(
                1 for item in cp_jt if self.cp_rows[item["index"]]["has_bf"]
            )

            p_cp = n_cp / w_n
            p_font = n_font / w_n
            p_bcss = n_bcss / w_n
            p_mmh = n_mmh / w_n

            # Intra-source normalized mode weights over present modes in this window.
            cp_counts_w = {"BF": len(cp_bf), "JT": len(cp_jt), "FULL": len(cp_full)}
            cp_w_sum = sum(active_cp_mode_ratios[m] for m, c in cp_counts_w.items() if c > 0)
            font_counts_w = {"FULL": len(font_full), "PATCH": len(font_patch)}
            font_raw_w = {"FULL": 1.0 - self.font_patch_fraction, "PATCH": self.font_patch_fraction}
            font_w_sum = sum(font_raw_w[t] for t, c in font_counts_w.items() if c > 0)

            def materialize(items, *, share, s_weight, mode_count):
                out = []
                for it in items:
                    if it["group_id"] is not None:
                        group_windows[it["group_id"]].append(update_id)
                    out.append(
                        V9Draw(
                            source=it["source"],
                            index=it["index"],
                            mode=it["mode"],
                            seed=it["seed"],
                            win_mode_count=mode_count,
                            win_bf_active_count=win_bf_active,
                            ref_index=it["ref_index"],
                            ref_id=it["ref_id"],
                            task=it["task"],
                            mask_kind=it["mask_kind"],
                            source_weight=s_weight,
                            source_share=share,
                            win_source_mode_count=mode_count,
                            group_id=it["group_id"],
                            draw_id=None,
                            mask_ids=(),
                        )
                    )
                return out

            buckets = []
            if cp_bf:
                w_m = p_cp * (active_cp_mode_ratios["BF"] / cp_w_sum)
                buckets.append(materialize(cp_bf, share=p_cp, s_weight=w_m, mode_count=len(cp_bf)))
            if cp_jt:
                w_m = p_cp * (active_cp_mode_ratios["JT"] / cp_w_sum)
                buckets.append(materialize(cp_jt, share=p_cp, s_weight=w_m, mode_count=len(cp_jt)))
            if cp_full:
                w_m = p_cp * (active_cp_mode_ratios["FULL"] / cp_w_sum)
                buckets.append(materialize(cp_full, share=p_cp, s_weight=w_m, mode_count=len(cp_full)))
            if font_full:
                w_f = p_font * ((font_raw_w["FULL"] / font_w_sum) if font_w_sum > 0 else 1.0)
                buckets.append(
                    materialize(font_full, share=p_font, s_weight=w_f, mode_count=len(font_full))
                )
            if font_patch:
                w_f = p_font * ((font_raw_w["PATCH"] / font_w_sum) if font_w_sum > 0 else 1.0)
                buckets.append(
                    materialize(font_patch, share=p_font, s_weight=w_f, mode_count=len(font_patch))
                )
            if bcss_list:
                buckets.append(
                    materialize(bcss_list, share=p_bcss, s_weight=p_bcss, mode_count=n_bcss)
                )
            if mmh_list:
                buckets.append(
                    materialize(mmh_list, share=p_mmh, s_weight=p_mmh, mode_count=n_mmh)
                )

            mbs = []
            for bucket in buckets:
                for j in range(0, len(bucket), mb):
                    mbs.append(bucket[j : j + mb])
            self.rng.shuffle(mbs)
            pos = 0
            for chunk in mbs:
                for d in chunk:
                    plan.append(d._replace(draw_id=f"e{epoch:03d}-u{update_id:05d}-d{pos:03d}"))
                    self.source_counts[d.source] += 1
                    self.source_task_counts[f"{d.source}:{d.task}"] += 1
                    pos += 1

        # Compute exact B2 / B2c same-update reunion statistics.
        n_groups = sum(1 for ws in group_windows.values() if len(ws) >= 2)
        reunited = sum(1 for ws in group_windows.values() if len(ws) >= 2 and len(set(ws)) == 1)
        self.last_epoch_reunion_stats = {
            "pair_mode": self.pair_mode,
            "n_groups": n_groups,
            "reunited_groups": reunited,
            "reunion_rate": (reunited / n_groups) if n_groups > 0 else 0.0,
        }
        self.plan = plan
        self.epoch = epoch
        self.cursor = 0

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
                v9_sampler_version=V9_SAMPLER_VERSION,
                identity=self.identity,
                base_identity=self.base_identity,
                rng=self.rng.getstate(),
                b2c_rng=self.b2c_rng.getstate(),
                active_stage=self.active_stage,
                stage_mbs_total=self.stage_mbs_total,
                stage_alloc=dict(self.stage_alloc),
                cp_queues=self.cp_queues,
                cp_cycles=dict(self.cp_cycles),
                cp_subpool_counts=self.cp_subpool_counts,
                cp_counts=self.cp_counts,
                cp_mb_cursor=self.cp_mb_cursor,
                jt_drawn=self.jt_drawn,
                jt_dual_drawn=self.jt_dual_drawn,
                full_b0_total_drawn=self.full_b0_total_drawn,
                full_b0_author_drawn=dict(self.full_b0_author_drawn),
                full_b0_author_char_queues=self.full_b0_author_char_queues,
                full_b0_author_scan_queues=self.full_b0_author_scan_queues,
                b2_full_seen=self.b2_full_seen,
                b2_grouped_allocated=self.b2_grouped_allocated,
                b2_char_queue=self.b2_char_queue,
                b2_combo_queues=self.b2_combo_queues,
                b2_scan_queues=self.b2_scan_queues,
                font_mbs_total=self.font_mbs_total,
                font_patch_mbs=self.font_patch_mbs,
                font_order=self.font_order,
                font_char_queues=self.font_char_queues,
                font_counts=self.font_counts,
                bcss_queue=self.bcss_queue,
                bcss_counts=self.bcss_counts,
                mmh_queue=self.mmh_queue,
                mmh_counts=self.mmh_counts,
                source_counts=dict(self.source_counts),
                source_task_counts=dict(self.source_task_counts),
                global_update_id=self.global_update_id,
                epoch=self.epoch,
                cursor=self.cursor,
                plan=[tuple(x) for x in self.plan],
                last_epoch_reunion_stats=dict(self.last_epoch_reunion_stats),
            )
        )

    def load_state_dict(self, state, *, allow_stage2_fork=False):
        expected_id = self.base_identity if allow_stage2_fork else self.identity
        saved_id = state.get("base_identity") if allow_stage2_fork else state.get("identity")
        if saved_id != expected_id:
            raise ValueError(
                "V9MultiSourceSampler identity mismatch "
                f"(allow_stage2_fork={allow_stage2_fork})"
            )
        state = deepcopy(state)
        self.rng.setstate(state["rng"])
        self.b2c_rng.setstate(state["b2c_rng"])
        self.active_stage = int(state["active_stage"])
        self.stage_mbs_total = int(state["stage_mbs_total"])
        self.stage_alloc = {s: int(state["stage_alloc"].get(s, 0)) for s in SOURCES}
        self.cp_queues = state["cp_queues"]
        self.cp_cycles = Counter(state["cp_cycles"])
        self.cp_subpool_counts = state["cp_subpool_counts"]
        self.cp_counts = state["cp_counts"]
        self.cp_mb_cursor = int(state["cp_mb_cursor"])
        self.jt_drawn = int(state["jt_drawn"])
        self.jt_dual_drawn = int(state["jt_dual_drawn"])
        self.full_b0_total_drawn = int(state.get("full_b0_total_drawn", 0))
        self.full_b0_author_drawn = {
            a: int(state.get("full_b0_author_drawn", {}).get(a, 0))
            for a in self._full_b0_authors
        }
        self.full_b0_author_char_queues = dict(state.get("full_b0_author_char_queues", {}))
        self.full_b0_author_scan_queues = dict(state.get("full_b0_author_scan_queues", {}))
        self.b2_full_seen = int(state["b2_full_seen"])
        self.b2_grouped_allocated = int(state["b2_grouped_allocated"])
        self.b2_char_queue = state["b2_char_queue"]
        self.b2_combo_queues = state["b2_combo_queues"]
        self.b2_scan_queues = state["b2_scan_queues"]
        self.font_mbs_total = int(state["font_mbs_total"])
        self.font_patch_mbs = int(state["font_patch_mbs"])
        self.font_order = state["font_order"]
        self.font_char_queues = state["font_char_queues"]
        self.font_counts = state["font_counts"]
        self.bcss_queue = state["bcss_queue"]
        self.bcss_counts = state["bcss_counts"]
        self.mmh_queue = state["mmh_queue"]
        self.mmh_counts = state["mmh_counts"]
        self.source_counts = Counter(state["source_counts"])
        self.source_task_counts = Counter(state["source_task_counts"])
        self.global_update_id = int(state["global_update_id"])
        self.epoch = int(state["epoch"])
        self.cursor = int(state["cursor"])
        self.plan = [V9Draw(*x) for x in state["plan"]]
        self.last_epoch_reunion_stats = dict(state.get("last_epoch_reunion_stats", {}))

    def statistics(self):
        if self.cursor != len(self.plan):
            raise ValueError("completed-epoch statistics require all draws to be consumed")
        total = max(len(self.plan), 1)
        by_src_draws = defaultdict(list)
        for d in self.plan:
            by_src_draws[d.source].append(d)

        src_rows_map = {
            "cp": (self.cp_rows, self.cp_counts),
            "font": (self.font_rows, self.font_counts),
            "bcss": (self.bcss_rows, self.bcss_counts),
            "mmh": (self.mmh_rows, self.mmh_counts),
        }
        by_source = {}
        for s in SOURCES:
            rows, cum_counts = src_rows_map[s]
            draws = by_src_draws[s]
            hits = Counter(d.index for d in draws)
            chars = {rows[d.index].get("character") for d in draws if rows}
            styles = {
                rows[d.index].get("calligrapher", rows[d.index].get("style_id"))
                for d in draws
                if rows
            }
            by_source[s] = dict(
                uses=len(draws),
                share=len(draws) / total,
                unique_records=len(hits),
                repeats=len(draws) - len(hits),
                unique_characters=len(chars - {None}),
                unique_styles=len(styles - {None}),
                cumulative_uses=int(self.source_counts[s]),
                cumulative_unique_records=sum(1 for c in cum_counts if c > 0),
            )

        cp_hits = Counter(d.index for d in by_src_draws["cp"])

        def cp_summary(indices):
            indices = list(indices)
            cum = sum(self.cp_counts[i] for i in indices)
            return dict(
                records=len(indices),
                uses=sum(cp_hits[i] for i in indices),
                unique=sum(i in cp_hits for i in indices),
                cumulative_uses=cum,
                cumulative_unique=sum(self.cp_counts[i] > 0 for i in indices),
                min=min((self.cp_counts[i] for i in indices), default=0),
                max=max((self.cp_counts[i] for i in indices), default=0),
                mean=cum / max(len(indices), 1),
            )

        def cp_groups(key):
            g = defaultdict(list)
            for i, r in enumerate(self.cp_rows):
                g[r[key]].append(i)
            return {k: cp_summary(ix) for k, ix in g.items()}

        grouped_draws = [d for d in by_src_draws["cp"] if d.group_id is not None]
        reg_full_draws = [
            d for d in by_src_draws["cp"] if d.mode == "FULL" and d.group_id is None
        ]
        b2_stats = dict(
            **self.last_epoch_reunion_stats,
            grouped_draws=len(grouped_draws),
            regular_full_draws=len(reg_full_draws),
            grouped_unique_targets=len({d.index for d in grouped_draws}),
            grouped_unique_refs=len({d.ref_id for d in grouped_draws if d.ref_id is not None}),
            grouped_repeat_rate=(
                (len(grouped_draws) - len({d.index for d in grouped_draws})) / len(grouped_draws)
                if grouped_draws
                else 0.0
            ),
        )

        # Window-level win_bf_active summary (one entry per update window).
        win_bfs = [
            self.plan[w0].win_bf_active_count
            for w0 in range(0, len(self.plan), self.update_size)
            if w0 < len(self.plan)
        ]

        return dict(
            epoch=self.epoch,
            stage=self.active_stage,
            total_draws=len(self.plan),
            modes=dict(Counter(d.mode for d in self.plan)),
            by_source=by_source,
            by_source_task=dict(Counter(f"{d.source}:{d.task}" for d in self.plan)),
            cumulative_by_source_task=dict(self.source_task_counts),
            records=cp_summary(range(len(self.cp_rows))),
            repeats=len(by_src_draws["cp"]) - len(cp_hits),
            by_pool=cp_groups("pool_type"),
            by_author=cp_groups("calligrapher"),
            by_character_summary=dict(
                total_characters=len({r.get("character") for r in self.cp_rows if "character" in r}),
                epoch_unique_characters=len(
                    {self.cp_rows[d.index].get("character") for d in by_src_draws["cp"]}
                ),
                cumulative_unique_characters=len(
                    {
                        self.cp_rows[i].get("character")
                        for i, c in enumerate(self.cp_counts)
                        if c > 0
                    }
                ),
            ),
            b2_group_stats=b2_stats,
            win_bf_active_summary=dict(
                min=min(win_bfs, default=0),
                max=max(win_bfs, default=0),
                mean=(sum(win_bfs) / len(win_bfs)) if win_bfs else 0.0,
                zero_windows=sum(1 for x in win_bfs if x == 0),
            ),
            cumulative_by_record=dict(zip(self.cp_ids, self.cp_counts)),
        )
