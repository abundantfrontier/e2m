"""75k unique programs -> compiler variants, CPU stages (resumable; every stage appends/skips by id).

Stages (python -m e2m.big.build <stage>):
  scan     ExeBench real_simple_io + synth_simple_io + synth_rich_io (+ existing tasks/scaled.jsonl specs) -> cheap filters,
           exact body dedupe, held-out/val leakage filter (name, C exact, C difflib>=0.92; spec>=0.9 after describe)
           -> OUT/cands.jsonl
  neardup  MinHash-LSH buckets over token 5-grams, confirm difflib>=0.92 on the normalized body -> OUT/unique.jsonl
  verify   capture tests at gcc -O0 in Unicorn (>=3 cases, stub must fail), then gcc -O0/-O1/-O2/-Os + clang -O2:
           compile, extract, assemble, run all tests in Unicorn. Keep program if gcc -O0 and -O2 pass. -> OUT/verify.jsonl
           (--limit N / --sample for the pilot)
  card     merge verify + specs (OUT/specs.jsonl from describe.py) + spec leakage filter -> OUT/programs.jsonl, data_card.json
"""
from __future__ import annotations
import argparse, difflib, hashlib, io, json, multiprocessing as mp, os, random, re, sys, time
from collections import Counter
from pathlib import Path

# CPU stages get CUDA_VISIBLE_DEVICES="" from run_big.sh (describe.py imports this module and needs the GPU)
ROOT = Path(".")
OUT = Path(os.environ.get("E2M_BIG_OUT", str(ROOT / "data" / "big75k")))
EXE = ROOT / "datasets" / "exebench"
SPLITS = ["train_real_simple_io", "train_synth_simple_io", "train_synth_rich_io", "train_real_compilable", "train_synth_compilable"]
JOBS = int(os.environ.get("E2M_BIG_JOBS", "10"))
VARIANTS = [("gcc", "-O0"), ("gcc", "-O1"), ("gcc", "-O2"), ("gcc", "-Os"), ("clang", "-O2")]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def rj(p):
    out = []
    if Path(p).is_file():
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try: out.append(json.loads(line))
                    except json.JSONDecodeError: pass
    return out


def wj(p, rows):
    tmp = Path(str(p) + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(p)


def norm_c(s): return re.sub(r"\s+", " ", re.sub(r"//.*|/\*.*?\*/", "", s, flags=re.S)).strip()
def h(s): return hashlib.sha1(s.encode()).hexdigest()[:16]


# ---------------- leakage refs (held-out + val), same rules as smallmodel-r1
_REF = None
def refs():
    global _REF
    if _REF is None:
        from e2m.loop.round9_common import all_tasks, heldout_ids, val_ids
        T = all_tasks(); ids = set(heldout_ids()) | set(val_ids())
        ts = [T[i] for i in ids if i in T]
        _REF = {"names": {t.sig().name for t in ts}, "c": [norm_c(t.reference_c) for t in ts],
                "spec": [re.sub(r"\s+", " ", (t.spec or "").lower()).strip() for t in ts], "ids": ids}
        _REF["c_hash"] = {h(c) for c in _REF["c"]}
    return _REF


def leak_reason(name, c_src):
    R = refs()
    if name in R["names"]: return "name_in_heldout_val"
    c = norm_c(c_src)
    if h(c) in R["c_hash"]: return "c_exact_heldout_val"
    sm = difflib.SequenceMatcher(autojunk=False); sm.set_seq2(c)
    for hc in R["c"]:
        sm.set_seq1(hc)
        if sm.real_quick_ratio() >= 0.92 and sm.quick_ratio() >= 0.92 and sm.ratio() >= 0.92: return "c_difflib>=0.92"
    return None


def spec_leak(spec):
    sp = re.sub(r"\s+", " ", (spec or "").lower()).strip()
    for hs in refs()["spec"]:
        a = difflib.SequenceMatcher(None, sp, hs)
        if a.real_quick_ratio() >= 0.9 and a.quick_ratio() >= 0.9 and a.ratio() >= 0.9: return True
    return False



# ---------------- ExeBench synth deps (psychec-inferred typedefs/macros): make the function self-contained
_BOILER = re.compile(r"^\s*(#define\s+(NULL|false|true)\b.*|typedef\s+(unsigned long size_t|long intptr_t|int bool)\b.*|/\*.*\*/\s*)$")
_TD = re.compile(r"typedef\s+((?:(?:unsigned|signed|const|volatile|int|char|short|long|float|double|_Bool|size_t|scalar_t__|u?int(?:8|16|32|64)_t|\s|\*)|/\*<<< orphan\*/)+?)\s*\b([A-Za-z_]\w*)\s*;")
_BUILTIN = re.compile(r"^(?:unsigned|signed|const|volatile|int|char|short|long|float|double|_Bool|size_t|u?int(?:8|16|32|64)_t|\s|\*)+$")

_STORAGE = re.compile(r"^\s*(?:(?:static|inline|__inline__|__inline|extern|__attribute__\s*\(\((?:used|unused|noinline|always_inline)\)\))\s+)+")

def synth_source(func_def, deps):
    """-> (resolved_func_def, cleaned_deps). Scalar typedefs are substituted into the function text so the harness
    signature parser sees builtin types; struct/union typedefs stay unresolved (rejected later by cheap filters)."""
    if not deps or deps == "None":
        return func_def, ""
    lines = []
    for ln in deps.splitlines():
        if _BOILER.match(ln):
            continue
        ln = ln.replace("typedef long intptr_t; typedef unsigned long uintptr_t;", "")
        lines.append(ln.replace("/*<<< orphan*/", ""))
    deps2 = "\n".join(lines).strip()
    tmap = {}
    for m in _TD.finditer(deps2):
        base = re.sub(r"\s+", " ", m.group(1).replace("/*<<< orphan*/", "")).strip()
        base = base.replace("scalar_t__", "long")
        if _BUILTIN.match(base):
            tmap[m.group(2)] = base
    out = func_def
    for _ in range(3):   # chained typedefs
        for k, v in tmap.items():
            out = re.sub(rf"\b{re.escape(k)}\b", v, out)
    return out, deps2

# ---------------- scan
def _scan_shard(args):
    split, shard = args
    import zstandard as zstd, ast
    from e2m.scale.pipeline import _candidate_from_row
    rows, rc = [], Counter()
    dctx = zstd.ZstdDecompressor()
    with open(shard, "rb") as fh, dctx.stream_reader(fh) as rd:
        for line in io.TextIOWrapper(rd, encoding="utf-8"):
            line = line.strip()
            if not line: continue
            row = json.loads(line); row = row.get("text") or row
            rc["rows"] += 1
            io_pairs = []
            for k in ("real_io_pairs", "angha_io_pairs", "synth_io_pairs"):
                v = row.get(k)
                if isinstance(v, str) and v not in ("", "None"):
                    try: v = ast.literal_eval(v)
                    except Exception: v = None
                if isinstance(v, list): io_pairs += v
            fdef, deps = (row.get("func_def") or ""), ""
            fdef, deps = synth_source(fdef, str(row.get("angha_deps") or ""))
            fdef = _STORAGE.sub("", fdef, count=1)   # unused static/inline functions are not emitted
            r2 = {"func_def": fdef, "fname": row.get("fname") or "", "path": row.get("path") or "",
                  "real_io_pairs": io_pairs}
            try:
                cand = _candidate_from_row(r2, "exebench")
            except Exception as e:  # noqa: BLE001
                rc["scan_error"] += 1; continue
            if cand is None: rc["none"] += 1; continue
            if cand["status"] != "keep": rc[str(cand["reason"]).split(":")[0]] += 1; continue
            lr = leak_reason(cand["fname"], cand["reference_c"])
            if lr: rc[lr] += 1; continue
            cand["split"] = split; cand["repo_path"] = r2["path"]
            if deps:
                cand["func_c"] = cand["reference_c"]; cand["deps"] = deps
                cand["reference_c"] = deps + "\n\n" + cand["reference_c"]
            rows.append(cand)
    return rows, rc


def stage_scan():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for sp in SPLITS:
        d = EXE / sp
        if not d.is_dir(): log("missing split", sp); continue
        jobs += [(sp, str(p)) for p in sorted(d.glob("*.jsonl.zst"))]
    log(f"scan: {len(jobs)} shards, {JOBS} workers")
    seen, cands, card = set(), [], {}
    t0 = time.time()
    with mp.get_context("spawn").Pool(JOBS, maxtasksperchild=4) as pool:
        for rows, rc in pool.imap(_scan_shard, jobs):
            sp = rows[0]["split"] if rows else "?"
            for r in rows:
                if r["body_hash"] in seen: rc["dup_body_exact"] += 1; continue
                seen.add(r["body_hash"]); cands.append(r); rc["kept"] += 1
            for row_sp in {r["split"] for r in rows} or {sp}:
                c = card.setdefault(row_sp, Counter()); c.update(rc)
    log(f"scan done {len(cands)} cands in {time.time()-t0:.0f}s")
    wj(OUT / "cands.jsonl", cands)
    (OUT / "scan_card.json").write_text(json.dumps({k: dict(v) for k, v in card.items()}, indent=1) + "\n")


# ---------------- near-dup
def _toks(c):
    return re.findall(r"[A-Za-z_]\w*|\d+|\S", re.sub(r"//.*|/\*.*?\*/", "", c, flags=re.S))


def _minhash(c, k=32):
    t = _toks(c); grams = {" ".join(t[i:i + 5]) for i in range(max(1, len(t) - 4))}
    hs = [int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "little") for g in grams]
    M = (1 << 61) - 1; out = []
    for i in range(k):
        a, b = 6364136223846793005 * (i + 1) % M | 1, 1442695040888963407 * (i + 3) % M
        out.append(min(((a * x + b) % M) for x in hs))
    return out


def _mh(args):
    i, c = args
    return i, _minhash(c)


def stage_neardup():
    from e2m.scale.parse_c import normalize_body
    C = rj(OUT / "cands.jsonl")
    log(f"neardup: {len(C)} cands")
    with mp.get_context("spawn").Pool(JOBS) as pool:
        sigs = dict(pool.imap_unordered(_mh, [(i, r["reference_c"]) for i, r in enumerate(C)], chunksize=256))
    buckets = {}
    norm = {}
    drop = set(); cmp_n = 0
    for i in range(len(C)):
        s = sigs[i]
        keys = [(b, tuple(s[b * 4:(b + 1) * 4])) for b in range(8)]
        cand_j = set()
        for k in keys: cand_j.update(buckets.get(k, ()))
        if i % 50000 == 0: log(f"neardup {i}/{len(C)} dropped={len(drop)}")
        ni = norm.setdefault(i, normalize_body(C[i]["reference_c"]))
        dup = False
        for j in list(cand_j)[:20]:
            nj = norm.setdefault(j, normalize_body(C[j]["reference_c"]))
            if min(len(ni), len(nj)) / max(1, len(ni), len(nj)) < 0.92: continue
            cmp_n += 1
            smx = difflib.SequenceMatcher(None, ni, nj, autojunk=False)
            if smx.quick_ratio() >= 0.92 and smx.ratio() >= 0.92: dup = True; break
        if dup: drop.add(i); continue
        for k in keys:
            bl = buckets.setdefault(k, [])
            if len(bl) < 40: bl.append(i)   # cap hot buckets (very short common bodies) to keep this O(n)
    U = [r for i, r in enumerate(C) if i not in drop]
    wj(OUT / "unique.jsonl", U)
    by = Counter(r["split"] for r in U); byd = Counter(C[i]["split"] for i in drop)
    (OUT / "neardup_card.json").write_text(json.dumps({"in": len(C), "near_dup_dropped": len(drop), "kept": len(U),
        "kept_by_split": by, "dropped_by_split": byd, "difflib_compares": cmp_n, "rule": "minhash LSH 8x4 on token 5-grams, confirm difflib>=0.92 on normalized body"}, indent=1) + "\n")
    log(f"neardup: kept {len(U)}, dropped {len(drop)}")


# ---------------- verify + variants
_CL = {}
def _compiler(name):
    if name not in _CL:
        from e2m.data.compile import find_tool
        _CL[name] = find_tool(name)
    return _CL[name]


def _variant(task, comp, opt):
    from e2m.data.compile import compile_c_asm, CompileError
    from e2m.data.extract import extract_function_asm, unsupported_instruction, ExtractError
    from e2m.harness.assemble import assemble
    from e2m.harness.tasks import run_task
    from e2m.loop.round7_common import strip_asm
    name = task.sig().name
    try:
        raw = compile_c_asm(task.reference_c, _compiler(comp), [opt])
    except Exception: return {"ok": False, "why": "compile"}
    try: asm = extract_function_asm(raw, name)
    except Exception: return {"ok": False, "why": "extract"}
    try: img = assemble(asm, syntax="att")
    except Exception: return {"ok": False, "why": "assemble"}
    try:
        entry = img.entry(name); off = entry - img.text_addr
        bad = unsupported_instruction(img.text[off:], entry)
        if bad: return {"ok": False, "why": "unsupported_insn"}
    except Exception: pass
    run = run_task(task, img, syntax="att", timeout_s=0.2)
    if not run.passed: return {"ok": False, "why": "test_fail"}
    return {"ok": True, "asm": strip_asm(asm).strip(), "size": run.code_size}


def _verify(cand):
    t0 = time.time()
    try:
        from e2m.scale.pipeline import _compile_ok, _verify_one
        from e2m.harness.tasks import task_from_dict
        r = None
        if cand.get("deps"):   # try the bare function first; fall back to the psychec deps only when it does not compile
            r = _compile_ok({**cand, "reference_c": cand["func_c"]})
            if r["status"] == "keep": cand = {**cand, "reference_c": cand["func_c"], "deps": None, "used_deps": False}
            elif r.get("reason") == "compile_error": r = None
        if r is None:
            r = _compile_ok(cand)
            if cand.get("deps"): cand = {**cand, "used_deps": True}
        if r["status"] != "keep":
            return {"id": cand["id"], "status": "reject", "reason": r.get("reason"), "split": cand["split"], "sec": time.time() - t0}
        r = _verify_one(r)
        if r["status"] != "pass":
            return {"id": cand["id"], "status": "reject", "reason": str(r.get("reason")).split(":")[0], "split": cand["split"], "sec": time.time() - t0}
        task = task_from_dict({"id": r["id"], "spec": "", "signature": r["signature"], "reference_c": r["reference_c"], "tests": r["tests"]})
        var, why = {}, {}
        for comp, opt in VARIANTS:
            v = _variant(task, comp, opt)
            k = f"{comp}{opt}"
            if v["ok"]: var[k] = {"asm": v["asm"], "size": v["size"]}
            else: why[k] = v["why"]
        if "gcc-O0" not in var or "gcc-O2" not in var:
            return {"id": cand["id"], "status": "reject", "reason": "variant_core_fail", "why": why, "split": cand["split"], "sec": time.time() - t0}
        return {"id": r["id"], "status": "pass", "split": cand["split"], "repo_path": cand.get("repo_path"), "fname": cand["fname"],
                "signature": r["signature"], "reference_c": r["reference_c"], "func_c": cand.get("func_c"), "deps": cand.get("deps"), "used_deps": cand.get("used_deps", False),
                "tests": r["tests"], "variants": var,
                "variant_fail": why, "sec": time.time() - t0}
    except Exception as e:  # noqa: BLE001
        return {"id": cand["id"], "status": "reject", "reason": "worker_error", "detail": str(e)[:200], "split": cand.get("split"), "sec": time.time() - t0}


def _verify_line(line):
    """Run _verify in a forked child (crash/hang isolation: a segfault or hang in the emulator can't kill the pool)."""
    import select, signal
    cand = json.loads(line)
    try:
        import e2m.scale.pipeline, e2m.harness.tasks  # noqa: F401  (warm imports in the worker before fork)
    except Exception:
        pass
    rfd, wfd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(rfd)
        try:
            data = json.dumps(_verify(cand), ensure_ascii=False).encode()
        except BaseException as e:  # noqa: BLE001
            data = json.dumps({"id": cand.get("id"), "status": "reject", "reason": "worker_error", "detail": str(e)[:200], "split": cand.get("split")}).encode()
        with os.fdopen(wfd, "wb") as w: w.write(data)
        os._exit(0)
    os.close(wfd)
    buf = b""; t0 = time.time(); timed_out = False
    with os.fdopen(rfd, "rb") as r:
        while True:
            left = 60 - (time.time() - t0)
            if left <= 0: timed_out = True; break
            rr, _, _ = select.select([r], [], [], left)
            if not rr: continue
            chunk = os.read(r.fileno(), 1 << 20)
            if not chunk: break
            buf += chunk
    if timed_out:
        try: os.kill(pid, signal.SIGKILL)
        except OSError: pass
    _, status = os.waitpid(pid, 0)
    try:
        return json.loads(buf.decode())
    except Exception:
        return {"id": cand.get("id"), "status": "reject", "reason": "timeout" if timed_out else f"crash_{status}", "split": cand.get("split"), "sec": time.time() - t0}


def _iter_lines(path, offs):
    with open(path, "rb") as fh:
        for o in offs:
            fh.seek(o); yield fh.readline().decode("utf-8")


def stage_verify(limit=0, seed=0, deadline_h=0.0):
    """Memory-lean: index unique.jsonl by byte offset, fixed shuffle (pilot = prefix of the full run), stream rows."""
    path = OUT / "unique.jsonl"
    offs, ids = [], []
    with open(path, "rb") as fh:
        while True:
            o = fh.tell(); line = fh.readline()
            if not line: break
            m = re.search(rb'"id": "([^"]+)"', line)
            offs.append(o); ids.append(m.group(1).decode() if m else "")
    done = set()
    if (OUT / "verify.jsonl").is_file():
        with open(OUT / "verify.jsonl", "rb") as fh:
            for line in fh:
                m = re.search(rb'"id": "([^"]+)"', line)
                if m: done.add(m.group(1).decode())
    order = list(range(len(offs))); random.Random(seed).shuffle(order)
    if limit: order = order[:limit]
    todo = [i for i in order if ids[i] not in done]
    log(f"verify: {len(offs)} unique, {len(done)} done, {len(todo)} to run, {JOBS} workers")
    t0 = time.time(); n = p = 0
    with open(OUT / "verify.jsonl", "a", encoding="utf-8") as f, mp.get_context("spawn").Pool(JOBS, maxtasksperchild=256) as pool:
        for r in pool.imap_unordered(_verify_line, _iter_lines(path, [offs[i] for i in todo]), chunksize=8):
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); n += 1; p += r["status"] == "pass"
            if n % 2000 == 0:
                f.flush(); el = time.time() - t0
                log(f"verify {n}/{len(todo)} pass={p} ({p/n:.1%}) {n/el:.1f}/s eta {(len(todo)-n)/(n/el)/3600:.2f}h")
            if deadline_h and time.time() - t0 > deadline_h * 3600: log("deadline"); break
    log(f"verify done: {n} run, {p} pass, {time.time()-t0:.0f}s")


# ---------------- card
def stage_card(target=75000):
    V = [r for r in rj(OUT / "verify.jsonl")]
    S = {r["id"]: r for r in rj(OUT / "specs.jsonl")}
    card = {"built": time.strftime("%Y-%m-%d %H:%M %Z"), "scan": json.loads((OUT / "scan_card.json").read_text()),
            "neardup": json.loads((OUT / "neardup_card.json").read_text())}
    rej = Counter(); vpass = []
    for r in V:
        if r["status"] == "pass": vpass.append(r)
        else: rej[r.get("reason")] += 1
    vb = Counter(); vf = Counter()
    for r in vpass:
        for k in r["variants"]: vb[k] += 1
        for k, w in (r.get("variant_fail") or {}).items(): vf[f"{k}:{w}"] += 1
    card["verify"] = {"run": len(V), "pass": len(vpass), "reject": dict(rej), "variants_pass": dict(vb), "variants_fail": dict(vf),
                      "cpu_s_per_cand": round(sum(r.get("sec", 0) for r in V) / max(1, len(V)), 3)}
    progs, sdrop = [], Counter()
    for r in vpass:
        s = S.get(r["id"])
        if not s: sdrop["no_spec_yet"] += 1; continue
        if s.get("status") != "ok": sdrop["spec_" + str(s.get("status"))] += 1; continue
        if spec_leak(s["spec"]): sdrop["spec_difflib>=0.9"] += 1; continue
        if r["id"] in refs()["ids"]: sdrop["heldout_val_id"] += 1; continue
        progs.append({**{k: r[k] for k in ("id", "split", "repo_path", "signature", "reference_c", "func_c", "tests", "variants") if k in r},
                      "spec": s["spec"], "user_prompt": s.get("user_prompt", ""), "spec_src": s.get("src", "qwen2.5-coder-7b")})
        if len(progs) >= target: break
    wj(OUT / "programs.jsonl", progs)
    nv = sum(len(p["variants"]) for p in progs)
    card["describe"] = {"specs": len(S), "dropped": dict(sdrop)}
    card["final"] = {"programs": len(progs), "variant_samples": nv, "by_split": dict(Counter(p["split"] for p in progs)),
                     "heldout_val_ids_in": sum(p["id"] in refs()["ids"] for p in progs)}
    (OUT / "data_card.json").write_text(json.dumps(card, indent=1) + "\n")
    print(json.dumps(card["final"], indent=1)); print(json.dumps(card["verify"], indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--deadline-h", type=float, default=0)
    ap.add_argument("--target", type=int, default=75000)
    a = ap.parse_args()
    if a.stage == "scan": stage_scan()
    elif a.stage == "neardup": stage_neardup()
    elif a.stage == "verify": stage_verify(a.limit, deadline_h=a.deadline_h)
    elif a.stage == "card": stage_card(a.target)
    else: sys.exit("unknown stage")
