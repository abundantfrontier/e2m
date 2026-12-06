"""Small-model test (smallmodel-r1), CPU data build.
A. round-9 verified edit pairs (runs/round9/pairs.jsonl; 0 held-out by construction, re-checked here)
B. English->asm: train-split ExeBench tasks, target = gcc -O2 listing, kept only if it passes every task test in Unicorn
C. synthetic (English, program, input, output): same listings, inputs = task test args, output = Unicorn return value
   (kept only when Unicorn's value equals the task's expected return)
Held-out (78 HumanEval/MBPP) and val (90) task ids are excluded from B/C; leakage checks vs held-out written to data_card.
"""
from __future__ import annotations
import difflib, hashlib, json, multiprocessing as mp, os, random, re, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
from e2m.loop.round7_common import read_jsonl, strip_asm
from e2m.loop.round9_common import all_tasks, edit_messages, heldout_ids, val_ids, split_of, OUT as R9
from e2m.train.format import asm_messages

ROOT = Path(".")
OUT = ROOT / "runs" / "smallmodel-r1"
IO_SYSTEM = ("You are an x86-64 emulator. Given a SysV AMD64 function in AT&T assembly and its arguments, "
             "reply with only the integer or float value it returns.")

def norm_c(s): return re.sub(r"\s+", " ", re.sub(r"//.*|/\*.*?\*/", "", s, flags=re.S)).strip()
def h(s): return hashlib.sha1(s.encode()).hexdigest()[:16]

def _build_task(tid):
    from e2m.harness.tasks import compile_reference_asm, run_task
    from e2m.loop.feedback import format_args
    t = all_tasks()[tid]
    try:
        asm = strip_asm(compile_reference_asm(t.reference_c, "-O2")).strip()
    except Exception as e:  # noqa: BLE001
        return {"task_id": tid, "ok": False, "why": "gcc"}
    run = run_task(t, asm, timeout_s=0.5)
    if not run.passed:
        return {"task_id": tid, "ok": False, "why": "tests"}
    ret_void = t.sig().ret is None or str(t.sig().ret) in ("void", "CType.VOID") or "void" == t.signature.split("(")[0].split()[0]
    io = []
    if not ret_void:
        for test, c in zip(t.tests, run.cases):
            rv = c.emu.return_value
            if rv is None or test.expected_return is None or not c.passed:
                continue
            if test.expected_buffers:   # keep return-only cases
                continue
            if isinstance(rv, float):
                rv = float(f"{rv:.6g}")
            io.append({"args": format_args(test.args), "ret": rv})
    return {"task_id": tid, "ok": True, "asm": asm, "size": run.code_size, "io": io}

def main():
    t0 = time.time()
    T = all_tasks(); H = heldout_ids(); V = val_ids()
    held = [T[i] for i in H]
    held_names = {t.sig().name for t in held}
    held_c = [norm_c(t.reference_c) for t in held]
    held_c_hash = {h(c) for c in held_c}
    held_spec = [re.sub(r"\s+", " ", (t.spec or "").lower()).strip() for t in held]
    bars = {r["task_id"]: r for r in read_jsonl(R9 / "bars.jsonl")}
    held_asm_hash = set()
    for tid in H:
        b = bars.get(tid) or {}
        for g in ("size", "speed"):
            if (b.get(g) or {}).get("asm"):
                held_asm_hash.add(h(strip_asm(b[g]["asm"]).strip()))
    card = {"built": time.strftime("%Y-%m-%d %H:%M %Z"), "heldout_tasks": len(H), "val_tasks": len(V)}

    # ---- A: edit pairs
    pairs = read_jsonl(R9 / "pairs.jsonl")
    A, leakA = [], {"heldout_task": 0, "asm_equals_heldout_bar": 0}
    for r in pairs:
        if split_of(r["task_id"]) == "heldout": leakA["heldout_task"] += 1; continue
        if h(strip_asm(r["tgt_asm"]).strip()) in held_asm_hash or h(strip_asm(r["src_asm"]).strip()) in held_asm_hash:
            leakA["asm_equals_heldout_bar"] += 1; continue
        msgs = edit_messages(T[r["task_id"]], r["goal"], r["src_asm"], r["src_val"])
        A.append({"src": "edit", "task_id": r["task_id"], "split": r["split"],
                  "messages": msgs + [{"role": "assistant", "content": f"```asm\n{strip_asm(r['tgt_asm']).strip()}\n```"}]})
    card["A_edit_pairs"] = {"in_file": len(pairs), "kept": len(A), "dropped": leakA,
                            "by_split": {s: sum(1 for x in A if x["split"] == s) for s in ("train", "val")}}

    # ---- B/C: train-split tasks only, leakage-filtered
    cand = [tid for tid in T if tid not in H and tid not in V]
    drop = {"name_in_heldout": 0, "c_exact_heldout": 0, "c_difflib>=0.92": 0, "spec_difflib>=0.9": 0}
    keep = []
    for tid in cand:
        t = T[tid]
        if t.sig().name in held_names: drop["name_in_heldout"] += 1; continue
        c = norm_c(t.reference_c)
        if h(c) in held_c_hash: drop["c_exact_heldout"] += 1; continue
        sm = difflib.SequenceMatcher(autojunk=False); sm.set_seq2(c)
        bad = False
        for hc in held_c:
            sm.set_seq1(hc)
            if sm.real_quick_ratio() >= 0.92 and sm.quick_ratio() >= 0.92 and sm.ratio() >= 0.92: bad = True; break
        if bad: drop["c_difflib>=0.92"] += 1; continue
        sp = re.sub(r"\s+", " ", (t.spec or "").lower()).strip()
        if any(difflib.SequenceMatcher(None, sp, hs).quick_ratio() >= 0.9 and difflib.SequenceMatcher(None, sp, hs).ratio() >= 0.9 for hs in held_spec):
            drop["spec_difflib>=0.9"] += 1; continue
        keep.append(tid)
    print(f"leak filter: {len(cand)} -> {len(keep)} ({time.time()-t0:.0f}s)", flush=True)
    with ProcessPoolExecutor(14, mp_context=mp.get_context("spawn")) as pool:
        built = list(pool.map(_build_task, keep, chunksize=8))
    okb = [b for b in built if b["ok"]]
    fail = {}
    for b in built:
        if not b["ok"]: fail[b["why"]] = fail.get(b["why"], 0) + 1
    B, C = [], []
    rng = random.Random(0)
    for b in okb:
        t = T[b["task_id"]]
        B.append({"src": "english_asm", "task_id": b["task_id"], "split": "train",
                  "messages": asm_messages(t.spec, t.signature, "default", b["asm"])})
        io = b["io"][:]; rng.shuffle(io)
        for x in io[:2]:
            user = (f"Specification: {(t.spec or '').strip()[:1200]}\nSignature: {t.signature}\n\n```asm\n{b['asm'][:3000]}\n```\n\n"
                    f"Arguments: {x['args'][:600]}\nWhat does it return?")
            C.append({"src": "synthetic_io", "task_id": b["task_id"], "split": "train",
                      "messages": [{"role": "system", "content": IO_SYSTEM}, {"role": "user", "content": user},
                                   {"role": "assistant", "content": json.dumps(x["ret"])}]})
    card["B_english_asm"] = {"candidate_train_tasks": len(cand), "leak_dropped": drop, "after_leak_filter": len(keep),
                             "gcc_or_test_fail": fail, "kept": len(B), "target": "gcc -O2 listing, passes all task tests in Unicorn"}
    card["C_synthetic_io"] = {"kept": len(C), "tasks": len({x['task_id'] for x in C}), "per_task_cap": 2,
                              "rule": "Unicorn return value on the task's test args, kept only when it equals the expected return; return-only cases"}
    rows = A + B + C
    ids = {x["task_id"] for x in rows}
    card["final_checks"] = {"examples": len(rows), "distinct_tasks": len(ids), "heldout_task_ids_in_train": len(ids & H),
                            "val_task_ids_in_train": len(ids & V), "val_ids_only_via_edit_pairs": True}
    with (OUT / "train.jsonl").open("w") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")
    (OUT / "data_card.json").write_text(json.dumps(card, indent=1) + "\n")
    print(json.dumps(card, indent=1)); print(f"done {time.time()-t0:.0f}s")
    return 0 if card["final_checks"]["heldout_task_ids_in_train"] == 0 else 3

if __name__ == "__main__":
    sys.exit(main())
