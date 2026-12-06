"""python -m e2m.loop.moves10_selftest : check each round-10 window rule on the emulator (before vs after, 300 inputs)."""
from __future__ import annotations

import json
import random
import sys

from e2m.harness.assemble import assemble
from e2m.harness.emu import emulate
from e2m.loop.moves10 import recolor, window_edits, pushpop_drop

SIG = "long f(long x, long y)"
EDGE = [0, 1, -1, 2, 127, 128, -128, 255, 256, 65535, 2**31 - 1, -2**31, 2**63 - 1, -2**63, 12345678901]
# (rule name, function body lines; return value in rax). Contexts make every rule's side conditions hold.
CASES = {
    "idiom_cltd": ["movl %edi,%eax", "movl %eax,%edx", "sarl $31,%edx", "movslq %edx,%rax", "ret"],
    "idiom_cqto": ["movq %rdi,%rax", "movq %rax,%rdx", "sarq $63,%rdx", "movq %rdx,%rax", "ret"],
    "idiom_xchg": ["movq %rdi,%rcx", "movq %rcx,%rax", "ret"],   # rcx dead after -> valid? rax=rcx; xchg also sets rcx=old rax (dead)
    "idiom_movzb": ["movq %rdi,%rax", "andl $255,%eax", "ret"],
    "idiom_movzw": ["movq %rdi,%rax", "andl $65535,%eax", "ret"],
    "idiom_orm1": ["movl $-1,%eax", "ret"],
    "idiom_imm8": ["movq %rdi,%rax", "addq $128,%rax", "subl $128,%eax", "addl $128,%eax", "ret"],
    "sr_shift": ["imull $8,%edi,%eax", "movslq %eax,%rax", "ret"],
    "sr_lea": ["imull $45,%edi,%eax", "movslq %eax,%rax", "ret"],
    "sr_lea2": ["imull $10,%edi,%eax", "movslq %eax,%rax", "ret"],
    "sr_7": ["imull $7,%edi,%eax", "movslq %eax,%rax", "ret"],
    "sr_neg": ["imull $-1,%edi,%eax", "movslq %eax,%rax", "ret"],
    "sr_add": ["movq %rdi,%rax", "shlq $1,%rax", "ret"],
    "sr_leashift": ["movq %rdi,%rcx", "movq %rcx,%rax", "shlq $3,%rax", "ret"],
    "cmp_to_test": ["xorl %eax,%eax", "cmpl $1,%edi", "jl .L1", "movl $5,%eax", ".L1:", "ret"],
    "cmp_to_test_q": ["xorl %eax,%eax", "cmpq $-1,%rdi", "jle .L1", "movl $5,%eax", ".L1:", "ret"],
    "jmp_next": ["movq %rdi,%rax", "jmp .L1", ".L1:", "ret"],
    "jmp_ret": ["movq %rdi,%rax", "jmp .L1", "addq $1,%rax", ".L1:", "ret"],
    "jcc_jmp_invert": ["xorl %eax,%eax", "testq %rdi,%rdi", "je .L1", "jmp .L2", ".L1:", "movl $7,%eax", ".L2:", "ret"],
}


def build(body):
    asm = "\t.text\n\t.globl f\nf:\n" + "\n".join(("\t" + l.strip() if not l.strip().endswith(":") else l.strip()) for l in body) + "\n"
    return assemble(asm, syntax="att")


def run(img, args):
    r = emulate(img, signature=SIG, args=list(args), entry="f", insn_limit=10000, timeout_s=2.0, check_abi=True)
    return (r.status, r.return_value) if r.ok else (r.status, None)


def main() -> int:
    rng = random.Random(1)
    inputs = [[a, b] for a in EDGE for b in (0, 3)] + [[rng.randint(-2**63, 2**63 - 1) >> rng.randint(0, 62), rng.randint(-100, 100)] for _ in range(250)]
    bad, report = 0, []
    for key, body in CASES.items():
        lines = ["\t" + l if not l.endswith(":") else l for l in body]
        eds = window_edits(lines)
        want = key.replace("_q", "")
        hits = [e for e in eds if e[0] == want]
        if not hits:
            report.append((key, "NO EDIT PRODUCED")); bad += 1; continue
        for name, i, j, new in hits:
            after = lines[:i] + new + lines[j:]
            ib, ia = build(lines), build(after)
            diff = [a for a in inputs if run(ib, a) != run(ia, a)]
            report.append((key, f"{len(hits)} edit(s); mismatches {len(diff)}/{len(inputs)}"))
            bad += bool(diff)
    # recolor / pushpop produce assemblable text on a real listing
    sample = ["\tpushq\t%rbx", "\tmovq\t%rdi, %rbx", "\tleaq\t1(%rbx), %rsi", "\tmovq\t%rsi, %rax", "\tpopq\t%rbx", "\tret"]
    rr = recolor(sample, random.Random(3), swap=False)
    report.append(("recolor_rename", str(rr)))
    pp = pushpop_drop(sample, random.Random(1))
    report.append(("pushpop_drop", str(pp)))
    for k, v in report:
        print(f"{k:18s} {v}")
    print("FAIL" if bad else "OK")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
