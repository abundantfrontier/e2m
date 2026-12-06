"""GPU stage: English spec + user prompt for verified programs, local Qwen2.5-Coder-7B-Instruct (bf16, batched HF generate).
Resumable: appends OUT/specs.jsonl, skips ids already there. Existing tasks/scaled.jsonl specs are reused (src=scaled).
Must run under ~/gpu.lock (see run_big.sh). Exit 5 if CUDA does not initialize.
"""
from __future__ import annotations
import json, os, re, sys, time
from pathlib import Path
from e2m.big.build import OUT, rj, log
from e2m.scale.llm import SYSTEM, SPEC_PROMPT

ROOT = Path(".")
MODEL = str(ROOT / "runs" / "models" / "Qwen2.5-Coder-7B-Instruct")  # local copy used by rounds 2-9


def parse(txt):
    m = re.search(r"\{.*\}", txt, re.S)
    if not m: return None, "no_json"
    try: o = json.loads(m.group(0))
    except Exception: return None, "bad_json"
    spec = str(o.get("spec") or "").strip(); user = str(o.get("user_prompt") or "").strip()
    try: ad = int(o.get("adequacy") or 0)
    except Exception: ad = 0
    if not spec or spec.count(";") > 3 or "{" in spec: return None, "spec_code"
    if len(spec) < 12: return None, "spec_short"
    if ad and ad < 2: return {"spec": spec, "user_prompt": user, "adequacy": ad}, "low_adequacy"
    return {"spec": spec, "user_prompt": user or spec.split(".")[0], "adequacy": ad}, "ok"


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    hours = float(os.environ.get("E2M_DESCRIBE_HOURS", "0") or 0)
    V = [r for r in rj(OUT / "verify.jsonl") if r["status"] == "pass"]
    done = {r["id"] for r in rj(OUT / "specs.jsonl")}
    f = open(OUT / "specs.jsonl", "a", encoding="utf-8")
    scaled = {r["id"]: r for r in rj(ROOT / "tasks" / "scaled.jsonl")}
    todo = []
    for r in V:
        if r["id"] in done: continue
        if r["id"] in scaled and scaled[r["id"]].get("spec"):
            s = scaled[r["id"]]
            f.write(json.dumps({"id": r["id"], "status": "ok", "spec": s["spec"], "user_prompt": s.get("user_prompt", ""), "src": "scaled-qwen3-14b"}) + "\n")
            continue
        todo.append(r)
    f.flush()
    if limit: todo = todo[:limit]
    log(f"describe: {len(V)} verified, {len(done)} done, {len(todo)} to generate")
    if not todo: return 0
    import torch
    try:
        torch.cuda.init(); x = torch.ones(4, device="cuda"); torch.cuda.synchronize(); assert float(x.sum()) == 4.0
    except Exception as e:  # noqa: BLE001
        log(f"CUDA init failed: {e}"); return 5
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
    def prompt(r):
        code = (r.get("func_c") or r["reference_c"]).strip()
        if len(code) > 2500: code = code[:2500] + "\n/* truncated */"
        if r.get("deps"):   # macros/typedefs the function uses, after the function so truncation never hides it
            code += "\n\n/* definitions used above */\n" + r["deps"].strip()[:1200]
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": SPEC_PROMPT.format(signature=r["signature"], code=code)}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    P = [(r["id"], prompt(r)) for r in todo]
    lens = {i: len(tok(p).input_ids) for i, p in P}
    P.sort(key=lambda x: lens[x[0]])
    bs = int(os.environ.get("E2M_DESCRIBE_BS", "48")); i = 0; t0 = time.time(); n = ok = 0; gen_tok = 0
    budget = int(os.environ.get("E2M_DESCRIBE_TOKBUDGET", "20000")); errs = 0   # (prompt+160) * batch; avoids OOM (OOM path hits broken NVML)
    while i < len(P):
        k = 1
        while k < bs and i + k < len(P) and (k + 1) * (lens[P[i + k][0]] + 160) <= budget: k += 1
        chunk = P[i:i + k]
        try:
            enc = tok([p for _, p in chunk], return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            errs += 1; log(f"gen error {errs} ({str(e)[:120]}); budget {budget} -> {budget // 2}")
            if errs > 3: log("too many CUDA errors; stopping GPU work"); return 6
            torch.cuda.empty_cache(); budget = max(2000, budget // 2); continue
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        gen_tok += int((out[:, enc["input_ids"].shape[1]:] != tok.eos_token_id).sum())
        for (rid, _), t in zip(chunk, texts):
            o, st = parse(t)
            rec = {"id": rid, "status": st, "src": "qwen2.5-coder-7b"}
            if o: rec.update(o)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); n += 1; ok += st == "ok"
        f.flush(); i += len(chunk)
        if n % 480 < len(chunk) or i >= len(P):
            el = time.time() - t0
            log(f"describe {i}/{len(P)} ok={ok} {n/el:.2f}/s {gen_tok/el:.0f} tok/s eta {(len(P)-i)/(n/el)/3600:.2f}h")
        if hours and time.time() - t0 > hours * 3600: log("describe time cap"); break
    el = time.time() - t0
    (OUT / f"describe_stats_{int(time.time())}.json").write_text(json.dumps({"n": n, "ok": ok, "sec": el, "per_s": n / el, "tok_s": gen_tok / el, "budget": budget, "errors": errs}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
