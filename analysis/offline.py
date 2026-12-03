"""Offline analysis (no model calls): MinHash accuracy and cost, threshold calibration, the
similarity of duplicates vs hard negatives, a threshold sweep, and a content-reuse dry run.

    .venv/bin/python analysis/offline.py        # writes analysis/offline.json

Labels come only from env/history.jsonl (similarity, calibration) and from verify.py's
PASS/FAIL (the sweep scores reuse decisions after the fact; nothing is tuned on it).
"""

import glob
import json
import os
import random
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import content  # noqa: E402
import minhash  # noqa: E402
import policy as P  # noqa: E402
from run import DATASETS, load_tasks, verify  # noqa: E402
from spartacus import tools as sp_tools  # noqa: E402

ALL = ["tickets", "bugs", "docs", "citations", "hosts", "configs", "code", "threads", "revisions", "logs"]
TAUS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


def minhash_accuracy(texts, rng):
    """Estimated vs exact Jaccard on random pairs of real task texts, and the time per call."""
    mh = minhash.MinHash()
    t0 = time.perf_counter()
    sigs = [mh.signature(t) for t in texts]
    sig_ms = 1000 * (time.perf_counter() - t0) / len(texts)
    sets = [minhash.shingles(t) for t in texts]
    index = minhash.LSHIndex(64, 2)
    for k, s in enumerate(sigs):
        index.add(k, s)
    t0 = time.perf_counter()
    for s in sigs[:200]:
        index.query(s, threshold=0.3)
    query_ms = 1000 * (time.perf_counter() - t0) / min(200, len(sigs))
    # error on pairs that share shingles (random pairs are mostly J = 0, which is trivially exact)
    errors, by_bin = [], {}
    for i in range(len(sigs)):
        for j, _ in index.query(sigs[i]):
            if j > i:
                exact = minhash.exact_jaccard(sets[i], sets[j])
                if exact > 0:
                    err = minhash.jaccard_est(sigs[i], sigs[j]) - exact
                    errors.append(abs(err))
                    by_bin.setdefault(min(int(exact * 10), 9), []).append(err)
    bins = {f"{b / 10:.1f}": {"n": len(v), "mean_error": sum(v) / len(v)} for b, v in sorted(by_bin.items())}
    return {"pairs": len(errors), "mae": sum(errors) / len(errors), "max_error": max(errors), "bins": bins,
            "signature_ms": sig_ms, "query_ms": query_ms, "index_size": len(sigs)}


def history_pairs(policy):
    """Ĵ of every LSH-candidate pair in history: same key + same answer (duplicates), same key +
    different answer (hard negatives), different key (other)."""
    out = {"duplicate": [], "hard_negative": [], "other_key": []}
    seen = set()
    for ident, (key, answer) in policy.entries.items():
        for other, j in policy.index.query(policy.index.sigs[ident]):
            pair = tuple(sorted((ident, other)))
            if other == ident or pair in seen:
                continue
            seen.add(pair)
            okey, oanswer = policy.entries[other]
            if key is None or okey != key:
                out["other_key"].append(j)
            elif P._answer_id(policy._comparable(answer)) == P._answer_id(policy._comparable(oanswer)):
                out["duplicate"].append(j)
            else:
                out["hard_negative"].append(j)
    return out


def decide(policy, task, tau, guard):
    """The policy's lookup with a given threshold, with or without the validation-key guard."""
    key = policy._key(task)
    if guard and key is None:
        return None
    near = policy.index.query(policy.mh.signature(policy.spec.text(task)), threshold=tau)
    same = [(i, j) for i, j in near if not guard or policy.entries[i][0] == key]
    if not same or len({P._answer_id(policy.entries[i][1]) for i, _ in same}) > 1:
        return None
    return same[0]


def sweep(dataset, policy, tasks):
    """Reuse rate and false-reuse rate per threshold, scored with verify.py (history-only index)."""
    folder = os.path.join(DATASETS, dataset)
    cache = {}

    def passes(tid, answer):
        k = (tid, json.dumps(answer, sort_keys=True))
        if k not in cache:
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
                json.dump(answer, f)
            cache[k] = verify(folder, tid, f.name)
            os.unlink(f.name)
        return cache[k]

    rows = []
    for guard in (True, False):
        for tau in TAUS:
            reused = wrong = 0
            for task in tasks:
                hit = decide(policy, task, tau, guard)
                if hit:
                    reused += 1
                    wrong += not passes(task["tid"], policy.entries[hit[0]][1])
            rows.append({"guard": guard, "tau": tau, "reused": reused, "false": wrong, "tasks": len(tasks)})
    # top candidate of every task (no guard): its similarity and whether its answer would pass
    top = []
    for task in tasks:
        near = policy.index.query(policy.mh.signature(policy.spec.text(task)), threshold=0.0, top_k=1)
        if near:
            other, j = near[0]
            top.append({"score": j, "same_key": policy.entries[other][0] == policy._key(task) is not None,
                        "pass": passes(task["tid"], policy.entries[other][1])})
    # the real policy at its calibrated threshold, with its reason for every decision
    reasons, examples = {}, []
    for task in tasks:
        hit = policy.lookup(task)
        reasons[policy.last["reason"]] = reasons.get(policy.last["reason"], 0) + 1
        if hit:
            examples.append({"tid": task["tid"], "match": hit["match"], "score": hit["score"],
                             "pass": passes(task["tid"], hit["answer"])})
        elif policy.last["reason"] == "key_mismatch" and policy.last["near"]:
            other, j = policy.last["near"][0]
            examples.append({"tid": task["tid"], "blocked": other, "score": j, "reason": "key_mismatch",
                             "would_pass": passes(task["tid"], policy.entries[other][1])})
    return rows, reasons, examples, top


def content_dry_run(dataset):
    """Every file of every scenario read once through the wrapped read_file, in name order."""
    counts = {"files": 0, "shortened": 0, "chars_in": 0, "chars_out": 0, "seconds": 0.0}
    for scen in sorted(glob.glob(os.path.join(DATASETS, dataset, "env", "scenarios", "*"))):
        content.reset()
        tools = {t.name: t for t in content.wrap_tools(sp_tools.core_tools(scen))}
        raw = {t.name: t for t in sp_tools.core_tools(scen)}
        for path in sorted(glob.glob(scen + "/**/*", recursive=True)):
            if os.path.isfile(path):
                rel = os.path.relpath(path, scen)
                full = raw["read_file"].run(path=rel)
                t0 = time.perf_counter()
                shown = tools["read_file"].run(path=rel)
                counts["seconds"] += time.perf_counter() - t0
                counts["files"] += 1
                counts["shortened"] += shown.startswith("[reuse]")
                counts["chars_in"] += len(full)
                counts["chars_out"] += len(shown)
    return counts


def content_sweep(datasets):
    """Characters saved by the dry run as MIN_SIM and MAX_RATIO vary (defaults restored after)."""
    defaults = content.MIN_SIM, content.MAX_RATIO
    rows = []
    for min_sim in (0.1, 0.3, 0.5, 0.7, 0.9):
        for max_ratio in (0.5, 0.75, 0.9):
            content.MIN_SIM, content.MAX_RATIO = min_sim, max_ratio
            for d in datasets:
                c = content_dry_run(d)
                rows.append({"dataset": d, "min_sim": min_sim, "max_ratio": max_ratio,
                             "saved": 1 - c["chars_out"] / c["chars_in"], "shortened": c["shortened"]})
    content.MIN_SIM, content.MAX_RATIO = defaults
    return rows


def main():
    rng = random.Random(580)
    report = {"datasets": {}}
    texts = []
    for d in ALL:
        env = os.path.join(DATASETS, d, "env")
        t0 = time.perf_counter()
        policy = P.TaskReuse(d, env)
        build_s = time.perf_counter() - t0
        tasks = load_tasks(env)
        texts += [policy.spec.text(t) for t in tasks]
        rows, reasons, examples, top = sweep(d, policy, tasks)
        entry = {
            "history": len(policy.entries), "incoming": len(tasks), "build_s": build_s,
            "threshold": policy.threshold, "calibration": policy.calibration,
            "pairs": history_pairs(policy), "sweep": rows, "reasons": reasons, "examples": examples, "top": top,
        }
        if os.path.isdir(os.path.join(env, "scenarios")):
            entry["content"] = content_dry_run(d)
        report["datasets"][d] = entry
        print(d, "threshold", policy.threshold, "reasons", reasons, flush=True)
    report["minhash"] = minhash_accuracy(texts, rng)
    report["content_sweep"] = content_sweep(["hosts", "configs", "code", "threads", "revisions", "logs"])
    with open(os.path.join(HERE, "offline.json"), "w") as f:
        json.dump(report, f, indent=1)
    print("minhash", report["minhash"])


if __name__ == "__main__":
    main()
