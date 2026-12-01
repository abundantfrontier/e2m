"""Round 9 shared helpers: output dir, task maps (held-out/val/train), the edit prompt used by both training and
the model stage, and the round-8 reference sets. No torch."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from e2m.loop.round7_common import ROOT, load_split, read_jsonl, strip_asm

OUT = Path(os.environ.get("E2M_R8_OUT", str(ROOT / "runs" / "round9")))   # round8 code reads the same variable
R8 = ROOT / "runs" / "round8"
LORA = Path(os.environ.get("E2M_R9_LORA", str(ROOT / "runs" / "r9-lora")))
LORA_PILOT = Path(os.environ.get("E2M_R9_LORA_PILOT", str(ROOT / "runs" / "r9-lora-pilot")))
MODEL = ROOT / "runs" / "models" / "Qwen2.5-Coder-7B-Instruct"

SYSTEM = ("You are an expert x86-64 assembly programmer and superoptimizer. You write GNU assembler "
          "AT&T syntax for Linux x86-64 (System V ABI), freestanding: no calls, no libc, no PIC/GOT.")
TRICKS = ("Tricks that often help: 32-bit registers when the upper half is not needed (writes zero-extend); xor reg,reg "
          "for zero; push imm8 / pop reg for small constants (3 bytes); lea for add/shift/copy without touching flags; "
          "one-operand mul when rdx is free; reuse a register that already holds a constant; drop test/cmp whose flags "
          "are already set by the previous arithmetic; setcc/cmov instead of branches; rotate loops so the test is at the "
          "bottom; dec+jnz counters; remove alignment padding (.p2align) for size.")


@lru_cache(maxsize=None)
def heldout_ids() -> frozenset:
    return frozenset(t.id for t in load_split("heldout"))


@lru_cache(maxsize=None)
def val_ids() -> frozenset:
    return frozenset(json.loads((ROOT / "eval" / "val_split.json").read_text())["task_ids"])


@lru_cache(maxsize=None)
def all_tasks() -> dict:
    """held-out + val + train (ExeBench scaled pool minus val) by id"""
    from e2m.harness.tasks import load_jsonl
    out = {t.id: t for t in load_jsonl(ROOT / "tasks" / "scaled.jsonl")}
    for t in load_split("heldout"):
        out[t.id] = t
    return out


def split_of(tid: str) -> str:
    if tid in heldout_ids():
        return "heldout"
    return "val" if tid in val_ids() else "train"


def edit_messages(task, goal: str, src_asm: str, src_val: int) -> list[dict[str, str]]:
    """The round-9 edit prompt (training pairs and the model stage use exactly this)."""
    unit = "bytes of .text" if goal == "size" else "executed instructions over the test inputs"
    target = (f"strictly SMALLER than {src_val} bytes of .text" if goal == "size"
              else f"FEWER executed instructions than {src_val} over the test inputs (at most {int(0.9 * src_val)} is a clear win)")
    user = (f"Signature: {task.signature}\n\nSpecification:\n{(task.spec or '').strip()[:2500]}\n\n"
            f"Reference C:\n```c\n{task.reference_c.strip()[:3000]}\n```\n\n"
            f"Starting listing ({src_val} {unit}):\n```asm\n{strip_asm(src_asm).strip()[:4000]}\n```\n\n"
            f"GOAL: {target}. {TRICKS}\nThe function must stay named `{task.sig().name}`, behave identically to the C on ALL "
            "inputs, and follow the ABI (preserve rbx, rbp, r12-r15). Reply with only the complete assembly in one ```asm block.")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def r8_verified_search_wins() -> set[tuple[str, str]]:
    """(task_id, goal) of round-8 search claims that passed round 8's final checks (base ISA)"""
    p = R8 / "audit.json"
    if not p.is_file():
        return set()
    return {(r["task_id"], r["goal"]) for r in json.loads(p.read_text())["rows"]
            if r["src"] == "search" and r["recheck_ok"] and r["holdout_ok"]}


def r8_search_best() -> dict[tuple[str, str], dict[str, Any]]:
    return {(r["task_id"], r["goal"]): r for r in read_jsonl(R8 / "search.jsonl") if r.get("isa") == "base" and r.get("best")}
