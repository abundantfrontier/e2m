"""Round-9 held-back input generator (written Fri Nov 27 2026, before any round-9 candidate existed; used only
in round 9's audit, stage E). Its families differ from diff3.py, diff31.py and diff_holdout.py:
- integer arrays: long (500..3000) arrays of small values with one late outlier; values at half the element
  range +- k; long runs of duplicates; +1 / -1 ramps and zigzags; all-MIN and all-MAX of the element type;
- int scalars: 10^k +- 1, 2^k +- 2 or 3, positive values 1,000..20,000, type MIN/MAX;
- strings: long (100..2000) mixed text, "abab" patterns, spaces only, digits with leading zeros;
- floats: random magnitudes 1e-300..1e300 with random sign, -0.0.
Length parameters follow their array. Inputs on which the oracle fails (3,000,000-instruction limit) or the
other compilations of the reference C disagree are skipped. Candidates get the v3.1 time policy:
20x the oracle's instructions per input, wall clock 10 s then a 60 s retry.
"""
from __future__ import annotations

import copy
import random
from typing import Any

from e2m.harness.assemble import Assembled, assemble
from e2m.harness.diff3 import Check3, _key, _length_params, agrees
from e2m.harness.diff31 import CAND_CAP, CAND_RATIO, WALL1, WALL2, _elem_range
from e2m.harness.emu import emulate
from e2m.harness.tasks import Task


def _scalar_range(task: Task, i: int) -> tuple[int, int]:
    try:
        c = task.sig().params[i].ctype
        bits = 8 * c.size
        return ((-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if c.signed else (0, (1 << bits) - 1))
    except Exception:  # noqa: BLE001
        return -(1 << 63), (1 << 63) - 1


def _arr(rng: random.Random, d: list[int], ptr: str) -> list[int]:
    lo, hi = _elem_range(ptr) or (-(1 << 31), (1 << 31) - 1)
    fam = rng.randrange(6)
    m = max(4, min(100, max([abs(x) for x in d] or [4])))
    if fam == 0:
        L = rng.randint(500, 3000)
        out = [rng.randint(max(lo, -m), min(hi, m)) for _ in range(L)]
        out[rng.randint(L // 2, L - 1)] = rng.choice([lo, hi, 10 * m, -10 * m])
    elif fam == 1:
        L = rng.choice([1, 2, 3, 4, 7, 12, len(d) or 3])
        h = hi // 2 if hi > 0 else 0
        out = [rng.choice([h, -h, h + 1, -h - 1, h - rng.randint(0, 3)]) for _ in range(L)]
    elif fam == 2:
        L = rng.randint(2, 400)
        v = rng.randint(max(lo, -m), min(hi, m))
        out = []
        while len(out) < L:
            out += [v] * rng.randint(1, 40)
            v = rng.randint(max(lo, -m), min(hi, m))
        out = out[:L]
    elif fam == 3:
        L = rng.randint(2, 600)
        s = rng.randint(max(lo, -m), min(hi, m))
        k = rng.choice([1, -1, 0])
        out = [s + (k * i if k else (i % 2) * 2 - 1) for i in range(L)]
    elif fam == 4:
        out = [rng.choice([lo, hi])] * rng.randint(1, 9)
    else:
        out = [rng.choice([lo, hi, 0, 1, -1, lo + 1, hi - 1]) for _ in range(rng.randint(1, 16))]
    return [min(hi, max(lo, x)) for x in out]


def _str(rng: random.Random, s: str) -> str:
    fam = rng.randrange(5)
    if fam == 0:
        return "".join(rng.choice("abcdefghijklmnopqrstuvwxyz ABCXYZ0123456789,.") for _ in range(rng.randint(100, 2000)))
    if fam == 1:
        p = "".join(rng.choice("ab") for _ in range(rng.randint(1, 3)))
        return (p * 400)[: rng.randint(2, 800)]
    if fam == 2:
        return " " * rng.randint(1, 50)
    if fam == 3:
        return "0" * rng.randint(1, 6) + "".join(rng.choice("0123456789") for _ in range(rng.randint(0, 12)))
    return (s or "a") * rng.randint(2, 30)


def case9(task: Task, seed_args: list[Any], rng: random.Random, lenp: dict[int, int]) -> list[Any]:
    out = copy.deepcopy(seed_args)
    for i, a in enumerate(out):
        if isinstance(a, bool):
            continue
        if isinstance(a, float):
            out[i] = rng.choice([-0.0, rng.choice([1, -1]) * 10.0 ** rng.uniform(-300, 300), float(rng.randint(-5, 5))])
        elif isinstance(a, int) and i not in lenp:
            lo, hi = _scalar_range(task, i)
            r = rng.random()
            if r < 0.25:
                v = rng.choice([1, -1]) * (10 ** rng.randint(1, 18) + rng.choice([-1, 0, 1]))
            elif r < 0.5:
                v = rng.choice([1, -1]) * ((1 << rng.randint(2, 62)) + rng.choice([-3, -2, 2, 3]))
            elif r < 0.8:
                v = rng.randint(1000, 20000)
            else:
                v = rng.choice([lo, hi])
            out[i] = min(hi, max(lo, v))
        elif isinstance(a, dict):
            d = a.get("data", a.get("value"))
            key = "data" if "data" in a else "value"
            if a.get("out") and not (isinstance(d, list) and len(set(map(str, d))) > 1) and not isinstance(d, str):
                continue
            if isinstance(d, str):
                a[key] = _str(rng, d)
            elif isinstance(d, list) and d and all(isinstance(x, int) and not isinstance(x, bool) for x in d):
                a[key] = _arr(rng, d, a.get("ptr", ""))
            elif isinstance(d, list) and d and all(isinstance(x, (int, float)) for x in d):
                a[key] = [rng.choice([1, -1]) * 10.0 ** rng.uniform(-300, 300) for _ in range(rng.randint(1, 40))]
    for i, j in lenp.items():
        if j < len(out) and isinstance(out[j], dict):
            d = out[j].get("data", out[j].get("value"))
            out[i] = len(d) if isinstance(d, list) else 0
    maxL = max([len(x["data"]) for x in out if isinstance(x, dict) and isinstance(x.get("data"), list) and not x.get("out")] or [0])
    for x in out:
        if isinstance(x, dict) and x.get("out") and isinstance(x.get("data"), list) and x["data"] and len(x["data"]) < maxL:
            x["data"] = x["data"] + [x["data"][0]] * (maxL - len(x["data"]))
    return out


def holdout9_check(task: Task, candidate: Assembled | str, oracle: Assembled | str, *, n: int = 2000, seed: int = 0,
                   consensus: list[Assembled] | None = None, max_tries: int | None = None) -> Check3:
    cand = candidate if isinstance(candidate, Assembled) else assemble(candidate, syntax="auto")
    orc = oracle if isinstance(oracle, Assembled) else assemble(oracle, syntax="auto")
    sig = task.sig()
    rng = random.Random(f"holdout9:{task.id}:{seed}")
    lenp = _length_params(task)
    seeds = [t.args for t in task.tests] or [[]]
    res = Check3(True)
    skipped = tries = 0
    max_tries = max_tries or 3 * n
    while res.n_cases < n and tries < max_tries:
        tries += 1
        args = case9(task, rng.choice(seeds), rng, lenp)
        r = emulate(orc, signature=sig, args=copy.deepcopy(args), entry=sig.name, insn_limit=3_000_000, timeout_s=5.0, check_abi=True)
        if not r.ok or not r.abi_ok or not agrees(consensus or [], sig, args, r, 3_000_000, 1.0):
            skipped += 1
            continue
        lim = min(CAND_CAP, max(20_000, CAND_RATIO * r.insn_count + 1000))
        noise = rng.getrandbits(32)
        c = emulate(cand, signature=sig, args=copy.deepcopy(args), entry=sig.name, insn_limit=lim, timeout_s=WALL1,
                    check_abi=True, entry_noise=noise)
        if c.status == "timeout":
            c = emulate(cand, signature=sig, args=copy.deepcopy(args), entry=sig.name, insn_limit=lim, timeout_s=WALL2,
                        check_abi=True, entry_noise=noise)
        res.n_cases += 1
        if not c.ok or not c.abi_ok or _key(c) != _key(r):
            res.ok = False
            res.detail = f"holdout9 mismatch: ref ret={r.return_value!r} cand ret={c.return_value!r} status={c.status}"[:240]
            res.counterexample = {"args": args, "ref_return": r.return_value, "cand_return": c.return_value, "cand_status": c.status}
            break
    res.notes.append(f"skipped {skipped} inputs the oracle could not run or that hit UB")
    if res.ok and res.n_cases < min(n, 100):
        res.ok = False
        res.detail = f"too few valid held-back inputs ({res.n_cases})"
    return res
