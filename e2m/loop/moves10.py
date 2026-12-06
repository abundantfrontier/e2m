"""Round 10 bigger search moves (upgrade 3.3): multi-instruction window rewrites, strength reduction, idiom
substitution, register recoloring, push/pop pair removal, window deletes. Pure functions on asm line lists; they
never decide validity (the tests and checker v3.1 do), but each rule is meant to be semantics-preserving under the
stated conditions, and moves10_selftest checks the unconditional ones on the emulator."""
from __future__ import annotations

import random
import re

from e2m.loop.round7_cpu import _is_insn

FAMS = {"a": ("rax", "eax", "ax", "al"), "b": ("rbx", "ebx", "bx", "bl"), "c": ("rcx", "ecx", "cx", "cl"),
        "d": ("rdx", "edx", "dx", "dl"), "si": ("rsi", "esi", "si", "sil"), "di": ("rdi", "edi", "di", "dil"),
        "bp": ("rbp", "ebp", "bp", "bpl"),
        **{f"r{n}": (f"r{n}", f"r{n}d", f"r{n}w", f"r{n}b") for n in range(8, 16)}}
NAME2 = {nm: (f, w) for f, names in FAMS.items() for w, nm in enumerate(names)}
CALLEE = {"b", "bp", "r12", "r13", "r14", "r15"}
HIGH8 = re.compile(r"%(ah|bh|ch|dh)\b")
IMPLICIT = re.compile(r"^\s*(mul|div|idiv|cltq|cltd|cqto|cwtl|cbtw|cwtd|rep|repz|repnz|stos|lods|scas|cmps|movs[bwlq]\s*$|"
                      r"cmpxchg|xlat|cpuid|syscall|imul[lqwb]?\s+%\w+\s*$|mul[lqwb]?\s)")
WRITE_ONLY = re.compile(r"^(mov[lqwb]?|movz\w+|movs\w+|lea[lqw]?|set\w+|pop[lqw]?)$")
INV = {"je": "jne", "jne": "je", "jl": "jge", "jge": "jl", "jle": "jg", "jg": "jle", "jb": "jae", "jae": "jb",
       "jbe": "ja", "ja": "jbe", "js": "jns", "jns": "js", "jz": "jnz", "jnz": "jz"}


def parse(line: str):
    """(mnemonic, [operands]) for an instruction line, else None"""
    if not _is_insn(line):
        return None
    s = line.split("#", 1)[0].strip()
    parts = s.split(None, 1)
    ops = [o.strip() for o in re.split(r",\s*(?![^()]*\))", parts[1])] if len(parts) > 1 else []
    return parts[0], ops


def _reg(op: str):
    m = re.fullmatch(r"%(\w+)", op)
    return m.group(1) if m else None


def _r64(name: str):
    f = NAME2.get(name)
    return FAMS[f[0]][0] if f else None


def _imm(op: str):
    m = re.fullmatch(r"\$(-?\d+)", op)
    return int(m.group(1)) if m else None


def _labels(lines):
    return {l.strip()[:-1]: i for i, l in enumerate(lines) if l.strip().endswith(":") and not l.strip().startswith(".p2")}


def _next_insn(lines, i):
    j = i
    while j < len(lines) and not _is_insn(lines[j]):
        j += 1
    return j if j < len(lines) else None


def _chain(k: int):
    """multiplier chain of lea scales (3,5,9) for k, or None"""
    out, n = [], k
    for f in (9, 5, 3):
        while n % f == 0 and n > 1 and len(out) < 3:
            out.append(f - 1); n //= f
    return out if n == 1 and out else None


def window_edits(lines: list[str]) -> list[tuple[str, int, int, list[str]]]:
    """every applicable window rewrite as (name, start, end_exclusive, replacement lines)"""
    E: list = []
    P = [parse(l) for l in lines]
    labs = _labels(lines)
    for i, p in enumerate(P):
        if not p:
            continue
        mn, ops = p
        q = P[i + 1] if i + 1 < len(P) else None
        # --- idioms
        if q and mn in ("movl", "movq") and len(ops) == 2 and q[0] in ("sarl", "sarq") and len(q[1]) == 2:
            if mn == "movl" and ops == ["%eax", "%edx"] and q[1] == ["$31", "%edx"]:
                E.append(("idiom_cltd", i, i + 2, ["\tcltd"]))
            if mn == "movq" and ops == ["%rax", "%rdx"] and q[1] == ["$63", "%rdx"]:
                E.append(("idiom_cqto", i, i + 2, ["\tcqto"]))
        if mn in ("movl", "movq") and len(ops) == 2 and _reg(ops[0]) and _reg(ops[1]) and ("%eax" in ops or "%rax" in ops):
            E.append(("idiom_xchg", i, i + 1, [f"\txchg{mn[-1]}\t{ops[0]}, {ops[1]}"]))
        if mn in ("andl", "andq") and len(ops) == 2 and _imm(ops[0]) in (255, 65535) and mn == "andl":
            r = _reg(ops[1])
            if r and NAME2.get(r, ("", 9))[1] == 1 and NAME2[r][0] in ("a", "b", "c", "d"):
                f = NAME2[r][0]
                if _imm(ops[0]) == 255:
                    E.append(("idiom_movzb", i, i + 1, [f"\tmovzbl\t%{FAMS[f][3]}, %{r}"]))
                else:
                    E.append(("idiom_movzw", i, i + 1, [f"\tmovzwl\t%{FAMS[f][2]}, %{r}"]))
        if mn in ("movl", "movq") and len(ops) == 2 and _imm(ops[0]) == -1 and _reg(ops[1]):
            E.append(("idiom_orm1", i, i + 1, [f"\tor{mn[-1]}\t$-1, {ops[1]}"]))
        if mn in ("addl", "addq", "subl", "subq") and len(ops) == 2 and _imm(ops[0]) == 128:
            op2 = {"add": "sub", "sub": "add"}[mn[:3]] + mn[3]
            E.append(("idiom_imm8", i, i + 1, [f"\t{op2}\t$-128, {ops[1]}"]))
        # --- strength reduction
        if mn in ("imull", "imulq") and len(ops) in (2, 3) and _imm(ops[0]) is not None:
            k = _imm(ops[0])
            src = _reg(ops[1]) if len(ops) == 3 else _reg(ops[1])
            dst = _reg(ops[-1])
            w = mn[-1]
            if src and dst and NAME2.get(src) and NAME2.get(dst):
                S = "%" + _r64(src)
                D = ("%" + dst)
                if k > 1 and (k & (k - 1)) == 0:
                    n = k.bit_length() - 1
                    body = [f"\tshl{w}\t${n}, {D}"] if n > 1 else [f"\tadd{w}\t{D}, {D}"]
                    pre = [] if src == dst else [f"\tmov{w}\t%{src}, {D}"]
                    E.append(("sr_shift", i, i + 1, pre + body))
                ch = _chain(k) if k > 1 else None
                if ch:
                    lines2 = [f"\tlea{w}\t({S},{S},{ch[0]}), {D}"]
                    Dq = "%" + _r64(dst)
                    for s_ in ch[1:]:
                        lines2.append(f"\tlea{w}\t({Dq},{Dq},{s_}), {D}")
                    E.append(("sr_lea", i, i + 1, lines2))
                if k in (6, 10, 12):
                    sc, post = {6: (2, f"\tadd{w}\t{D}, {D}"), 10: (4, f"\tadd{w}\t{D}, {D}"), 12: (2, f"\tshl{w}\t$2, {D}")}[k]
                    E.append(("sr_lea2", i, i + 1, [f"\tlea{w}\t({S},{S},{sc}), {D}", post]))
                if k == 7 and src != dst:
                    E.append(("sr_7", i, i + 1, [f"\tlea{w}\t(,{S},8), {D}", f"\tsub{w}\t%{src}, {D}"]))
                if k == -1:
                    pre = [] if src == dst else [f"\tmov{w}\t%{src}, {D}"]
                    E.append(("sr_neg", i, i + 1, pre + [f"\tneg{w}\t{D}"]))
        if mn in ("shll", "shlq", "sall", "salq") and (len(ops) == 1 or (len(ops) == 2 and _imm(ops[0]) == 1)):
            r = ops[-1]
            E.append(("sr_add", i, i + 1, [f"\tadd{mn[3]}\t{r}, {r}"]))
        if mn in ("movl", "movq") and q and q[0] in ("shll", "shlq", "sall", "salq") and len(ops) == 2 and len(q[1]) == 2 and \
                _imm(q[1][0]) in (1, 2, 3) and _reg(ops[0]) and _reg(ops[1]) == _reg(q[1][1]) and mn[-1] == q[0][3]:
            n, a, b = _imm(q[1][0]), ops[0][1:], ops[1][1:]
            S = "%" + (_r64(a) or a)
            E.append(("sr_leashift", i, i + 2, [f"\tlea{mn[-1]}\t(,{S},{1 << n}), %{b}"]))
        # --- compare / branch windows
        if mn in ("cmpl", "cmpq") and q and len(ops) == 2 and _reg(ops[1]) and _imm(ops[0]) in (1, -1):
            j = q[0]
            k = _imm(ops[0])
            m2 = {(1, "jl"): "jle", (1, "jge"): "jg", (1, "jb"): "je", (1, "jae"): "jne",
                  (-1, "jle"): "js", (-1, "jg"): "jns"}.get((k, j))
            if m2 and len(q[1]) == 1:
                E.append(("cmp_to_test", i, i + 2, [f"\ttest{mn[-1]}\t{ops[1]}, {ops[1]}", f"\t{m2}\t{q[1][0]}"]))
        # --- jumps
        if mn == "jmp" and len(ops) == 1:
            L = ops[0]
            j = i + 1
            while j < len(lines) and not _is_insn(lines[j]) and not lines[j].strip().startswith(".p2align") \
                    and lines[j].strip().endswith(":"):
                if lines[j].strip()[:-1] == L:
                    E.append(("jmp_next", i, i + 1, []))
                    break
                j += 1
            if L in labs:
                nj = _next_insn(lines, labs[L])
                if nj is not None and parse(lines[nj])[0] in ("ret", "retq"):
                    E.append(("jmp_ret", i, i + 1, ["\tret"]))
        if mn in INV and q and q[0] == "jmp" and len(ops) == 1 and len(q[1]) == 1:
            L1 = ops[0]
            if i + 2 < len(lines) and lines[i + 2].strip() == L1 + ":":
                E.append(("jcc_jmp_invert", i, i + 2, [f"\t{INV[mn]}\t{q[1][0]}"]))
    return E


def _fam_text(lines, f):
    pat = re.compile(r"%(" + "|".join(FAMS[f]) + r")\b")
    return pat


def _defined_first(lines, f) -> bool | None:
    pat = _fam_text(lines, f)
    for l in lines:
        if not _is_insn(l) or not pat.search(l):
            continue
        mn, ops = parse(l)
        if mn.startswith("push"):
            return True
        if mn.startswith("xor") and len(ops) == 2 and ops[0] == ops[1]:
            return True
        if WRITE_ONLY.match(mn) and ops and pat.fullmatch(ops[-1]) is not None and not any(pat.search(o) for o in ops[:-1]):
            return True
        return False
    return None  # unused


def recolor(lines: list[str], rng: random.Random, swap: bool | None = None):
    insn = [l for l in lines if _is_insn(l)]
    text = "\n".join(insn)
    if HIGH8.search(text):
        return None
    used = {f for f in FAMS if re.search(r"%(" + "|".join(FAMS[f]) + r")\b", text)}
    implicit = any(IMPLICIT.match(l.strip()) for l in insn)
    excl = {"a"} | ({"c", "d"} if implicit else set()) | ({"c"} if "%cl" in text else set())
    xs = [f for f in sorted(used) if f not in excl and _defined_first(lines, f)]
    if not xs:
        return None
    free = [f for f in FAMS if f not in used and f not in excl]
    if swap is None:
        swap = rng.random() < 0.4 or not free
    X = rng.choice(xs)
    if swap:
        ys = [f for f in xs if f != X and (f in CALLEE) == (X in CALLEE)]
        if not ys:
            return None
        Y = rng.choice(ys)
        mp = {X: Y, Y: X}
        name = "recolor_swap"
    else:
        ys = [f for f in free if X in CALLEE or f not in CALLEE]
        if not ys:
            return None
        legacy = [f for f in ys if f in ("b", "c", "d", "si", "di", "bp")]
        Y = rng.choice(legacy if legacy and rng.random() < 0.5 else ys)
        mp = {X: Y}
        name = "recolor_rename"

    def sub(m):
        nm = m.group(1)
        f = NAME2.get(nm)
        if f and f[0] in mp:
            return "%" + FAMS[mp[f[0]]][f[1]]
        return m.group(0)
    new = [re.sub(r"%(\w+)", sub, l) if _is_insn(l) else l for l in lines]
    return (name, new) if new != lines else None


def pushpop_drop(lines: list[str], rng: random.Random):
    pushes = [(i, parse(l)) for i, l in enumerate(lines) if parse(l) and parse(l)[0].startswith("push") and parse(l)[1]]
    pairs = []
    for i, (mn, ops) in pushes:
        for j in range(i + 1, len(lines)):
            p = parse(lines[j])
            if p and p[0].startswith("pop") and p[1] == ops:
                pairs.append((i, j)); break
    if not pairs:
        return None
    i, j = rng.choice(pairs)
    return ("pushpop_drop", [l for k, l in enumerate(lines) if k not in (i, j)])


def window_delete(lines: list[str], rng: random.Random):
    idx = [i for i, l in enumerate(lines) if _is_insn(l) and not l.strip().startswith(("ret", "jmp"))]
    runs = [i for i in idx if i + 1 < len(lines) and _is_insn(lines[i + 1]) and not lines[i + 1].strip().startswith("ret")]
    if not runs:
        return None
    i = rng.choice(runs)
    n = rng.choice([2, 3])
    end = i + 1
    while end < len(lines) and end - i < n and _is_insn(lines[end]) and not lines[end].strip().startswith("ret"):
        end += 1
    return ("window_delete", lines[:i] + lines[end:]) if end - i >= 2 else None


LOW_WEIGHT = {"idiom_xchg": 0.15}   # applies to nearly every register mov, valid only when the source is dead


def big_move(lines: list[str], rng: random.Random, goal: str = "size"):
    """(name, new_lines) or None. Recoloring only changes encodings, so it is used for size jobs only."""
    r = rng.random()
    if goal == "speed":   # window 60%, push/pop 20%, window delete 20% (no recolor)
        r = 0.0 if r < 0.6 else (0.8 if r < 0.8 else 0.95)
    if r < 0.5:
        ed = [e for e in window_edits(lines) if rng.random() < LOW_WEIGHT.get(e[0], 1.0)]
        if not ed:
            return None
        name, i, j, new = rng.choice(ed)
        return name, lines[:i] + new + lines[j:]
    if r < 0.75:
        return recolor(lines, rng)
    if r < 0.85:
        return pushpop_drop(lines, rng)
    return window_delete(lines, rng)


class Mover:
    """mutate8 plus (when big) the round-10 moves; .last names the move used"""

    def __init__(self, isa: bool, big: bool, p_big: float = 0.4, goal: str = "size"):
        from e2m.loop.round8 import mutate8
        self._m8, self.isa, self.big, self.p, self.goal = mutate8, isa, big, p_big, goal
        self.last = "r8"

    def __call__(self, lines, rng):
        self.last = "r8"
        if self.big and rng.random() < self.p:
            r = big_move(lines, rng, self.goal)
            if r:
                self.last = r[0]
                return r[1]
        return self._m8(lines, rng, self.isa)
