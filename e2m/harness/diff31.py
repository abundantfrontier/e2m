"""Round-9 equivalence checker (v3.1): checker v3 plus extreme values, larger inputs and a deterministic
time policy.

Why: round 8's held-back audit removed two search claims that v3 had accepted.
- he114_min_subarray_sum: wrong when an int64 array holds INT64_MIN (v3 never drew element-type extremes).
- mbpp256_count_primes: right answer but about 12x the oracle's instructions at n=1023 and about 24x at
  n=4000; the audit hit the 1.8 s wall clock. v3 never drew such n, because the oracle instruction limit
  (10x the largest test) dropped them.

What v3.1 adds on top of Checker3 (everything else is unchanged):
1. Extreme-value family: 1-3 array elements set to the element type's MIN/MAX/MIN+1/MAX-1, and non-length
   int scalars set to their type's MIN/MAX/MIN+1/MAX-1/0/+-1. Inputs where the other compilations of the
   reference C disagree (signed overflow etc.) are still dropped by the UB filter.
2. Larger-input family: non-length int scalars drawn from 2^k+-1 (k = 8..12) or 300..4096; arrays grown to
   300..2048 elements. The oracle runs these with a raised limit (3,000,000 instructions, 5 s wall).
3. Stress set: up to 32 pool inputs (oracle run <= 600,000 instructions) from families 1-2 always join the acceptance selection (right after the
   tests, the edge cover and the dependence pairs), so even quick checks see them.
4. Time policy: a candidate may use at most 20x the oracle's instruction count + 1,000 on each input
   (the v3 rule, but the 5,000,000 cap is raised to 60,000,000 so large inputs are judged by the ratio). The wall
   clock is no longer a verdict: the wall limit is 10 s, and an input that hits it is re-run once with 60 s.
   Exceeding the instruction budget is a rejection ("slower than 20x the oracle"); only a second wall
   timeout is reported as "unverified" (also a rejection).
"""
from __future__ import annotations

import copy
import random
import time

from e2m.harness.diff3 import Check3, Checker3, _key
from e2m.harness.emu import emulate

BIG_ORACLE_LIMIT = 3_000_000
BIG_ORACLE_WALL = 5.0
CAND_RATIO = 20
CAND_CAP = 60_000_000
WALL1, WALL2 = 10.0, 60.0
N_STRESS = 32
BIG_KEEP_INSN = 600_000   # stress inputs whose oracle run is longer are not kept (check time)


def _elem_range(ptr) -> tuple[int, int] | None:
    p = str(ptr)
    for bits in (8, 16, 32, 64):
        if p in (f"i{bits}", f"int{bits}"):
            return -(1 << (bits - 1)), (1 << (bits - 1)) - 1
        if p in (f"u{bits}", f"uint{bits}"):
            return 0, (1 << bits) - 1
    return None


class Checker31(Checker3):
    version = "v3.1"

    def __init__(self, task, oracle, **kw):
        self.stress: list[dict] = []
        self.ladder = 0
        super().__init__(task, oracle, **kw)
        self._build_stress()

    # ---------------------------------------------------------- scalar ranges
    def _srange(self, i: int) -> tuple[int, int] | None:
        try:
            c = self.task.sig().params[i].ctype
            if c.kind in ("ptr", "float"):
                return None
            bits = 8 * c.size
            return ((-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if c.signed else (0, (1 << bits) - 1))
        except Exception:  # noqa: BLE001
            return None

    def _int_arrays(self, out):
        return [i for i, a in enumerate(out) if isinstance(a, dict) and isinstance(a.get("data"), list) and a["data"]
                and all(isinstance(x, int) and not isinstance(x, bool) for x in a["data"])
                and (not a.get("out") or self._io(a))]

    @staticmethod
    def _io(a) -> bool:
        from e2m.harness import diff as D
        return D._is_input_output(a)

    def _fix_lengths(self, out):
        for i, j in self.lenp.items():
            if i < len(out) and j < len(out) and isinstance(out[j], dict) and isinstance(out[j].get("data"), list):
                out[i] = len(out[j]["data"])

    def _extreme(self, out, rng: random.Random) -> None:
        for j in self._int_arrays(out):
            if rng.random() < 0.7:
                lo, hi = _elem_range(out[j].get("ptr", "")) or (-(1 << 31), (1 << 31) - 1)
                d = list(out[j]["data"])
                for _ in range(rng.randint(1, min(3, len(d)))):
                    d[rng.randrange(len(d))] = rng.choice([lo, hi, lo + 1, hi - 1])
                out[j]["data"] = d
        for i, a in enumerate(out):
            if isinstance(a, int) and not isinstance(a, bool) and i not in self.lenp and rng.random() < 0.5:
                r = self._srange(i)
                if r:
                    lo, hi = r
                    out[i] = rng.choice([lo, hi, lo + 1, hi - 1, 0, 1, -1 if lo < 0 else 2])

    def _large(self, out, rng: random.Random) -> None:
        touched = False
        for i, a in enumerate(out):
            if isinstance(a, int) and not isinstance(a, bool) and i not in self.lenp and rng.random() < 0.6:
                r = self._srange(i)
                if r and r[1] >= 4096:
                    out[i] = rng.choice([(1 << rng.randint(8, 12)) + rng.choice([-1, 0, 1]), rng.randint(300, 4096)])
                    touched = True
        arrs = self._int_arrays(out)
        if arrs and (not touched or rng.random() < 0.5):
            j = rng.choice(arrs)
            d = out[j]["data"]
            L0 = len(d)
            L = rng.randint(300, 2048)
            m = max(1, min(1000, max(abs(x) for x in d)))
            lo, hi = _elem_range(out[j].get("ptr", "")) or (-(1 << 31), (1 << 31) - 1)
            fam = rng.random()
            if fam < 0.5:
                new = [rng.randint(max(lo, -m), min(hi, m)) for _ in range(L)]
            elif fam < 0.75:
                new = sorted(rng.randint(max(lo, -m), min(hi, m)) for _ in range(L))
            else:
                new = [d[k % L0] for k in range(L)]
            out[j]["data"] = new
            for i in self._int_arrays(out) + [k for k, a in enumerate(out) if isinstance(a, dict) and a.get("out")]:
                if i != j and isinstance(out[i].get("data"), list) and len(out[i]["data"]) == L0 and out[i]["data"]:
                    f = out[i]["data"]
                    out[i]["data"] = [f[k % L0] for k in range(L)]
        self._fix_lengths(out)

    # ---------------------------------------------------------- stress set (separate from the v3 pool)
    # The v3 pool, its edge cover, dependence pairs and selection are built by Checker3 untouched (same rng stream),
    # so every v3 input is still checked: v3.1 is a strict superset of v3's inputs. The stress inputs below come from a
    # second rng and are run in addition to the v3 selection.
    def _build_stress(self) -> None:
        rng = random.Random(f"v31:{self.task.id}")
        seeds = [t.args for t in self.task.tests] or [[]]
        pool_args = [p["args"] for p in self.pool[:200]]
        t0 = time.monotonic()
        # scaling ladder: each non-length int scalar set to 1000 / 2047 / 4000 / 4096 on the first tests' other arguments,
        # so a candidate whose cost grows faster than the oracle's is caught at an affordable n
        from e2m.harness.diff3 import agrees as _agrees
        for targs in seeds[:3]:
            for i, a in enumerate(targs):
                if not (isinstance(a, int) and not isinstance(a, bool)) or i in self.lenp:
                    continue
                sr = self._srange(i)
                if not sr or sr[1] < 4096:
                    continue
                for v in (1000, 2047, 4000, 4096):
                    base = copy.deepcopy(targs)
                    base[i] = v
                    r = self._ref(base, limit=max(self.insn_limit, BIG_ORACLE_LIMIT), timeout=BIG_ORACLE_WALL)
                    if not r.ok or not r.abi_ok or r.insn_count > max(self.insn_limit, BIG_KEEP_INSN):
                        continue
                    if not _agrees(self.consensus, self.sig, base, r, max(self.insn_limit, r.insn_count * 2), BIG_ORACLE_WALL / 6):
                        continue
                    self.ladder += 1
                    self.stress.append({"args": base, "key": _key(r), "insn": r.insn_count, "edges": set(), "fam": "ladder"})
        n_ladder = len(self.stress)
        tries = 0
        while len(self.stress) < N_STRESS + n_ladder and tries < 1500 and time.monotonic() - t0 < 60.0:
            tries += 1
            base = copy.deepcopy(rng.choice(seeds if rng.random() < 0.5 or not pool_args else pool_args))
            k = tries % 4
            if k in (0, 1):
                self._extreme(base, rng); fam = "extreme"
            elif k == 2:
                self._large(base, rng); fam = "large"
            else:
                self._large(base, rng); self._extreme(base, rng); fam = "large+extreme"
            r = self._ref(base, limit=max(self.insn_limit, BIG_ORACLE_LIMIT), timeout=BIG_ORACLE_WALL)
            if not r.ok or not r.abi_ok or r.insn_count > max(self.insn_limit, BIG_KEEP_INSN):
                continue
            from e2m.harness.diff3 import agrees
            if not agrees(self.consensus, self.sig, base, r, max(self.insn_limit, r.insn_count * 2), BIG_ORACLE_WALL / 6):
                continue
            self.stress.append({"args": base, "key": _key(r), "insn": r.insn_count, "edges": set(), "fam": fam})

    def selection(self, n: int, seed: int = 0) -> list:
        """v3's selection (indices into the pool) followed by the stress inputs (as dicts)"""
        return list(super().selection(n, seed)) + list(self.stress)

    # ---------------------------------------------------------- check
    def _run_cand(self, cand, p, rng):
        lim = min(CAND_CAP, max(20_000, CAND_RATIO * p["insn"] + 1000))
        noise = rng.getrandbits(32)
        c = emulate(cand, signature=self.sig, args=copy.deepcopy(p["args"]), entry=self.sig.name,
                    insn_limit=lim, timeout_s=WALL1, check_abi=True, entry_noise=noise)
        if c.status == "timeout":
            c = emulate(cand, signature=self.sig, args=copy.deepcopy(p["args"]), entry=self.sig.name,
                        insn_limit=lim, timeout_s=WALL2, check_abi=True, entry_noise=noise)
        return c

    def check(self, candidate, n: int = 2000, seed: int = 0, quick: int | None = None,
              time_budget_s: float = 600.0) -> Check3:
        from e2m.harness.assemble import Assembled, assemble
        try:
            cand = candidate if isinstance(candidate, Assembled) else assemble(candidate, syntax="auto")
        except Exception as exc:  # noqa: BLE001
            return Check3(False, detail=f"candidate does not assemble: {str(exc)[:160]}")
        if n > len(self.pool):
            self.extend(n)
        sel = self.selection(n, seed)
        if quick:
            sel = sel[:quick] + list(self.stress[:8])
        rng = random.Random(f"noise:{self.task.id}:{seed}")
        cov: set = set()
        keys = set()
        res = Check3(True, oracle_outputs_distinct=self.oracle_distinct)
        t_start = time.monotonic()
        for i in sel:
            if time.monotonic() - t_start > time_budget_s:
                res.ok = False
                res.detail = f"unverified: time budget {time_budget_s:.0f}s ran out after {res.n_cases} inputs"
                res.notes.append(res.detail)
                return res
            p = i if isinstance(i, dict) else self.pool[i]
            c = self._run_cand(cand, p, rng)
            res.n_cases += 1
            cov |= p["edges"]
            if not c.ok or not c.abi_ok or _key(c) != p["key"]:
                ref = self._ref(p["args"], limit=max(self.insn_limit, BIG_ORACLE_LIMIT), timeout=BIG_ORACLE_WALL)
                res.ok = False
                if c.status == "insn_limit":
                    res.notes.append(f"slower than {CAND_RATIO}x the oracle's instruction count ({p['insn']}) on this input")
                elif c.status == "timeout":
                    res.notes.append("unverified: wall clock ran out twice (10 s, then 60 s)")
                res.detail = (f"mismatch: ref ret={ref.return_value!r} cand ret={c.return_value!r} "
                              f"cand status={c.status}")[:240]
                res.counterexample = {"args": p["args"], "ref_return": ref.return_value, "cand_return": c.return_value,
                                      "cand_status": c.status, "family": p.get("fam")}
                return res
            keys.add(_key(c))
        res.cand_outputs_distinct = len(keys)
        res.edge_coverage = round(len(cov) / max(1, len(self.edges)), 4)
        if self.static_dirs:
            res.branch_dir_coverage = round(min(1.0, len(self.edges) / max(1, self.static_dirs + 1)), 4)
        if self.oracle_distinct >= 2 and len(keys) <= 1 and not quick:
            res.ok = False
            res.detail = "output-diversity guard: oracle outputs vary, candidate's do not"
        if not quick and res.edge_coverage < 0.95:
            res.ok = False
            res.detail = f"acceptance set covers only {res.edge_coverage:.0%} of the oracle's discovered edges"
        if len(self.pool) < 20 and not quick:
            res.ok = False
            res.detail = f"too few valid inputs ({len(self.pool)})"
        return res
