"""smallmodel-r2 training set (CPU): big75k programs x compiler variants + round-9 edit pairs + synthetic IO.
Leakage filters exactly as smallmodel-r1 (vs held-out: task id, name, C exact, C difflib>=0.92, spec>=0.9), applied again here
on top of the build-time filter (which also covered val). Writes runs/<tag>/train.jsonl and data_card.json (r1-compatible keys).
"""
from __future__ import annotations
import difflib, json, os, random, re, sys, time
from collections import Counter
from pathlib import Path
from e2m.big.build import OUT as BIG, rj, norm_c, h
from e2m.loop.round7_common import strip_asm
from e2m.loop.round9_common import all_tasks, edit_messages, heldout_ids, val_ids, split_of, OUT as R9
from e2m.train.format import asm_messages
from e2m.loop.smallmodel_data import IO_SYSTEM

ROOT = Path(".")
TAG = os.environ.get("E2M_SM_TAG", "smallmodel-r2")
OUT = ROOT / "runs" / TAG
GOAL = {"gcc-O2": "default", "clang-O2": "default", "gcc-O1": "default", "gcc-Os": "size", "gcc-O0": "unoptimized"}
IO_PER_PROG = int(os.environ.get("E2M_SM_IO_PER", "1"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    T = all_tasks(); H = heldout_ids(); V = val_ids()
    held = [T[i] for i in H]
    held_names = {t.sig().name for t in held}
    held_c = [norm_c(t.reference_c) for t in held]; held_c_hash = {h(c) for c in held_c}
    held_spec = [re.sub(r"\s+", " ", (t.spec or "").lower()).strip() for t in held]
    bars = {r["task_id"]: r for r in rj(R9 / "bars.jsonl")}
    held_asm_hash = {h(strip_asm(b[g]["asm"]).strip()) for tid in H for b in [bars.get(tid) or {}] for g in ("size", "speed") if (b.get(g) or {}).get("asm")}
    card = {"built": time.strftime("%Y-%m-%d %H:%M %Z"), "heldout_tasks": len(H), "val_tasks": len(V), "big75k_card": json.loads((BIG / "data_card.json").read_text())}
    # A: edit pairs (same as r1)
    pairs = rj(R9 / "pairs.jsonl"); A = []; leakA = Counter()
    for r in pairs:
        if split_of(r["task_id"]) == "heldout": leakA["heldout_task"] += 1; continue
        if h(strip_asm(r["tgt_asm"]).strip()) in held_asm_hash or h(strip_asm(r["src_asm"]).strip()) in held_asm_hash: leakA["asm_equals_heldout_bar"] += 1; continue
        msgs = edit_messages(T[r["task_id"]], r["goal"], r["src_asm"], r["src_val"])
        A.append({"src": "edit", "task_id": r["task_id"], "split": r["split"], "messages": msgs + [{"role": "assistant", "content": f"```asm\n{strip_asm(r['tgt_asm']).strip()}\n```"}]})
    card["A_edit_pairs"] = {"in_file": len(pairs), "kept": len(A), "dropped": dict(leakA), "by_split": dict(Counter(x["split"] for x in A))}
    # B/C: big75k programs, re-run r1 leakage filter vs held-out
    P = rj(BIG / "programs.jsonl")
    drop = Counter(); B = []; C = []; rng = random.Random(0); vcount = Counter(); kept_prog = 0
    for p in P:
        name = re.search(r"([A-Za-z_]\w*)\s*\(", p["signature"]).group(1)
        if p["id"] in H or p["id"] in V: drop["heldout_or_val_id"] += 1; continue
        if name in held_names: drop["name_in_heldout"] += 1; continue
        c = norm_c(p.get("func_c") or p["reference_c"])
        if h(c) in held_c_hash: drop["c_exact_heldout"] += 1; continue
        sm = difflib.SequenceMatcher(autojunk=False); sm.set_seq2(c); bad = False
        for hc in held_c:
            sm.set_seq1(hc)
            if sm.real_quick_ratio() >= 0.92 and sm.quick_ratio() >= 0.92 and sm.ratio() >= 0.92: bad = True; break
        if bad: drop["c_difflib>=0.92"] += 1; continue
        sp = re.sub(r"\s+", " ", p["spec"].lower()).strip()
        if any(difflib.SequenceMatcher(None, sp, hs).quick_ratio() >= 0.9 and difflib.SequenceMatcher(None, sp, hs).ratio() >= 0.9 for hs in held_spec):
            drop["spec_difflib>=0.9"] += 1; continue
        seen_asm = set(); kept_prog += 1
        for k, v in p["variants"].items():
            a = v["asm"].strip()
            g = GOAL.get(k, "default")
            if h(a) in held_asm_hash or (g, a) in seen_asm: drop["variant_dup_or_heldout_asm"] += 1; continue
            seen_asm.add((g, a)); vcount[k] += 1
            B.append({"src": f"english_asm:{k}", "task_id": p["id"], "split": "train", "messages": asm_messages(p["spec"], p["signature"], g, a)})
        o2 = p["variants"].get("gcc-O2", {}).get("asm")
        io = [t for t in p["tests"] if "ret" in t and not t.get("bufs")]; rng.shuffle(io)
        for t in io[:IO_PER_PROG]:
            ret = t["ret"]; ret = float(f"{ret:.6g}") if isinstance(ret, float) else ret
            user = (f"Specification: {p['spec'].strip()[:1200]}\nSignature: {p['signature']}\n\n```asm\n{o2[:3000]}\n```\n\n"
                    f"Arguments: {json.dumps(t['args'])[:600]}\nWhat does it return?")
            C.append({"src": "synthetic_io", "task_id": p["id"], "split": "train", "messages": [{"role": "system", "content": IO_SYSTEM}, {"role": "user", "content": user}, {"role": "assistant", "content": json.dumps(ret)}]})
    card["B_english_asm"] = {"candidate_train_tasks": len(P), "leak_dropped": dict(drop), "after_leak_filter": kept_prog, "kept": len(B),
                             "programs": kept_prog, "variants": dict(vcount), "gcc_or_test_fail": {},
                             "target": "5 compiler variants (gcc -O0/-O1/-O2/-Os, clang -O2), each passes all tests in Unicorn; goal: O2/O1/clang=default, Os=size, O0=unoptimized"}
    card["C_synthetic_io"] = {"kept": len(C), "tasks": len({x['task_id'] for x in C}), "per_task_cap": IO_PER_PROG, "rule": "Unicorn return value (captured at gcc -O0, re-checked on every variant); return-only cases"}
    rows = A + B + C; random.Random(1).shuffle(rows)
    ids = {x["task_id"] for x in rows}
    card["final_checks"] = {"examples": len(rows), "distinct_tasks": len(ids), "heldout_task_ids_in_train": len(ids & H), "val_task_ids_in_train": len(ids & V), "val_ids_only_via_edit_pairs": True}
    with (OUT / "train.jsonl").open("w") as f:
        for x in rows: f.write(json.dumps(x) + "\n")
    (OUT / "data_card.json").write_text(json.dumps(card, indent=1) + "\n")
    print(json.dumps({k: card[k] for k in ("A_edit_pairs", "B_english_asm", "C_synthetic_io", "final_checks")}, indent=1))
    return 0 if card["final_checks"]["heldout_task_ids_in_train"] == 0 else 3


if __name__ == "__main__":
    sys.exit(main())
