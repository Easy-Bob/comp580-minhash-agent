"""Run the Spartacus agent over one dataset's incoming stream and log per-task metrics.

    python run.py --dataset tickets --config baseline [--limit 3] [--run 0] [--resume]

Configs: baseline | task | content | both.
For each task, in `seq` order:
  1. (task, both) ask policy.py for a verified answer to reuse; if it gives one, write it
     and skip the agent entirely.
  2. Otherwise build a fresh working directory: INSTRUCTIONS.md, history.jsonl, task.json and,
     for corpus datasets, the task's scenario files. It never contains hidden/.
  3. Run the agent. (content, both) read_file/grep/bash are wrapped by content.py.
  4. Grade answer.json with the dataset's own verify.py and keep only PASS/FAIL. Only a PASS
     answer is handed back to the policy for indexing.
One JSON line per task goes to results/<dataset>/<config>/run<k>.jsonl.

The agent itself is the unmodified harness default (same prompt and execution settings for all
four configs). --resume skips tasks already logged, so a run stopped by the provider (credits,
daily quota) continues where it stopped.

Free tier (--tier free, with the free key exported): --min-interval spaces the model requests to
stay under the per-minute limit (the pauses are not counted in wall_s), and --wait-quota sleeps
through a daily-quota stop instead of exiting.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from spartacus import Harness, tools as sp_tools

HERE = os.path.dirname(os.path.abspath(__file__))
DATASETS = os.path.join(HERE, "Assignment2_COMP_580", "assignment2", "datasets")
MODEL = "gemini-3.5-flash-lite"
PROMPT = ("Follow INSTRUCTIONS.md in this directory to answer the request in task.json. "
          "Write the result to answer.json.")
RETRIES, RETRY_WAIT_S = 3, 60
CONFIGS = {"baseline": (False, False), "task": (True, False),
           "content": (False, True), "both": (True, True)}
QUOTA_TZ = ZoneInfo("America/Los_Angeles")  # Gemini's daily quotas reset at midnight Pacific time
_PACE = {"interval": 0.0, "last": 0.0, "sent": 0}  # --min-interval; last request; requests sent


def load_tasks(env):
    """Incoming tasks in stream order (by `seq`, then tid for a stable tie-break)."""
    folder = os.path.join(env, "incoming")
    tasks = [json.load(open(os.path.join(folder, n), encoding="utf-8"))
             for n in sorted(os.listdir(folder)) if n.endswith(".json")]
    return sorted(tasks, key=lambda t: (t.get("seq", 0), t["tid"]))


def scenario_dir(env, ident):
    """A task's scenario folder. Tasks write the id loosely (`flt-1722`, `FLT1722`) and the folder is
    `FLT-1722`, so match on letters and digits only, as the dataset's same-item rule does."""
    key = re.sub(r"[^a-z0-9]", "", str(ident).lower())
    root = os.path.join(env, "scenarios")
    for name in sorted(os.listdir(root)):
        if re.sub(r"[^a-z0-9]", "", name.lower()) == key:
            return os.path.join(root, name)
    raise FileNotFoundError("no scenario folder for %r in %s" % (ident, root))


def make_workdir(env, task, workdir):
    """A clean directory holding exactly what the agent may see for this task."""
    shutil.rmtree(workdir, ignore_errors=True)
    os.makedirs(workdir)
    for name in sorted(os.listdir(env)):
        src = os.path.join(env, name)
        if name in ("incoming", "scenarios"):
            continue
        (shutil.copytree if os.path.isdir(src) else shutil.copy)(src, os.path.join(workdir, name))
    if task.get("scenario"):  # corpus datasets: mount scenarios/<id>/* at the top level
        scen = scenario_dir(env, task["scenario"])
        shutil.copytree(scen, workdir, dirs_exist_ok=True)
    with open(os.path.join(workdir, "task.json"), "w", encoding="utf-8") as f:
        json.dump(task, f, indent=2)


def verify(dataset_dir, tid, answer_path):
    """PASS/FAIL from the dataset's verify.py; its detail (which names the label) is dropped."""
    proc = subprocess.run([sys.executable, os.path.join(dataset_dir, "verify.py"),
                           "--tid", tid, "--answer", answer_path],
                          capture_output=True, text=True)
    return proc.returncode == 0


def pace(stats):
    """Hold the next model request until --min-interval has passed since the previous one."""
    wait = _PACE["last"] + _PACE["interval"] - time.perf_counter()
    if wait > 0:
        time.sleep(wait)
        stats["paced_s"] += wait  # deliberate idling, kept out of wall_s
    _PACE["last"] = time.perf_counter()
    _PACE["sent"] += 1


def wait_for_quota(error):
    """Sleep until the daily quota resets (5 min past midnight Pacific), an hour at most per nap."""
    now = datetime.now(QUOTA_TZ)
    reset = (now + timedelta(days=1)).replace(hour=0, minute=5, second=0, microsecond=0)
    seconds = min((reset - now).total_seconds(), 3600)
    print("quota stop after %d requests from this run: %s | sleeping %.0f min" % (
        _PACE["sent"], " ".join(error.split())[-160:], seconds / 60), flush=True)
    time.sleep(seconds)


def using_paid_key():
    """True when the harness would send the key kept in ~/.config/spartacus/env (the paid one)."""
    from spartacus import config, provider
    if not os.path.exists(config.CONFIG_PATH):
        return False
    paid = [line.split("=", 1)[1].strip() for line in open(config.CONFIG_PATH) if "=" in line]
    return provider.api_key("gemini") in paid


def run_agent(workdir, wrap, stats):
    """Run Spartacus once; count requests, tool calls and tokens from its events."""
    def on_event(kind, payload):
        if kind == "assistant":
            stats["requests"] += 1
            usage = payload.get("usage") or {}
            stats["input_tokens"] += usage.get("input", 0)
            stats["output_tokens"] += usage.get("output", 0)
            pace(stats)  # before the next request goes out
        elif kind == "tool_start":
            stats["tool_calls"] += 1

    extra = wrap(sp_tools.core_tools(workdir)) if wrap else None  # same names win in Harness
    agent = Harness(workdir, model=MODEL, on_event=on_event, extra_tools=extra)
    try:
        pace(stats)  # the task's first request
        agent.run(PROMPT)
    except Exception as error:  # a provider fault is a failed task, not a dead run
        stats["error"] = "%s: %s" % (type(error).__name__, error)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", choices=CONFIGS, default="baseline")
    ap.add_argument("--limit", type=int, default=0, help="first N tasks only (0 = all)")
    ap.add_argument("--run", type=int, default=0, help="repeat index, for the output name")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--resume", action="store_true", help="keep logged tasks, run only the rest")
    ap.add_argument("--tier", choices=("paid", "free"), default="paid",
                    help="whose quota the run uses (saved with every row); free needs the free key exported")
    ap.add_argument("--min-interval", type=float, default=0.0,
                    help="seconds between model requests, to stay under a per-minute limit")
    ap.add_argument("--wait-quota", action="store_true",
                    help="when the daily quota is used up, sleep until it resets instead of stopping")
    args = ap.parse_args(argv)
    _PACE["interval"] = args.min_interval
    if args.tier == "free" and using_paid_key():
        sys.exit("--tier free, but the harness would send the paid key: export the free key first")

    use_task, use_content = CONFIGS[args.config]
    dataset_dir = os.path.join(DATASETS, args.dataset)
    env = os.path.join(dataset_dir, "env")
    tasks = load_tasks(env)[: args.limit or None]

    policy = None
    if use_task:
        import policy as policy_mod
        t0 = time.perf_counter()
        policy = policy_mod.TaskReuse(args.dataset, env)  # indexes env/history.jsonl only
        build_s = time.perf_counter() - t0
    wrap = None
    if use_content:
        import content
        wrap = content.wrap_tools

    out_dir = os.path.join(args.out, args.dataset, args.config)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "run%d.jsonl" % args.run)
    work_root = os.path.join(HERE, "work", args.dataset, args.config)

    done = {}
    if args.resume and os.path.exists(out_path):
        done = {r["tid"]: r for r in map(json.loads, open(out_path, encoding="utf-8")) if "tid" in r}

    print("== %s %s/%s run%d tier=%s, %d tasks already logged" % (
        time.strftime("%m-%d %H:%M"), args.dataset, args.config, args.run, args.tier, len(done)), flush=True)
    with open(out_path, "a" if done else "w", encoding="utf-8") as log:
        if policy and not done:
            log.write(json.dumps({"index_build_s": build_s}) + "\n")
        for task in tasks:
            if task["tid"] in done:
                row = done[task["tid"]]
                if policy and row["passed"] and not row["reused"]:  # rebuild the index as it was
                    with open(os.path.join(work_root, task["tid"], "answer.json"), encoding="utf-8") as f:
                        policy.add(task, json.load(f))
                continue
            workdir = os.path.join(work_root, task["tid"])
            answer_path = os.path.join(workdir, "answer.json")
            # HTTP 429 (provider rate limit) is not the task's fault: wait and start the task over
            while True:
                for attempt in range(RETRIES + 1):
                    stats = {"tid": task["tid"], "seq": task.get("seq"), "reused": False, "tier": args.tier,
                             "requests": 0, "tool_calls": 0, "input_tokens": 0, "output_tokens": 0,
                             "lookup_s": 0.0, "content_s": 0.0, "paced_s": 0.0, "attempts": attempt + 1}
                    t0 = time.perf_counter()
                    make_workdir(env, task, workdir)

                    hit = None
                    if policy:
                        t1 = time.perf_counter()
                        hit = policy.lookup(task)  # None, or {"answer": {...}, "match": id, "score": J}
                        stats["lookup_s"] = time.perf_counter() - t1
                    if hit:
                        stats.update(reused=True, match=hit.get("match"), score=hit.get("score"))
                        with open(answer_path, "w", encoding="utf-8") as f:
                            json.dump(hit["answer"], f)
                    else:
                        if wrap:
                            content.reset()
                        run_agent(workdir, wrap, stats)
                        if wrap:
                            stats.update(content.stats())
                    if "HTTP 429" not in stats.get("error", "") or attempt == RETRIES:
                        break
                    time.sleep(RETRY_WAIT_S)
                if "HTTP 429" in stats.get("error", "") and args.wait_quota:
                    wait_for_quota(stats["error"])  # still refused after the retries: a daily quota
                    continue
                break
            if any(code in stats.get("error", "") for code in ("HTTP 402", "HTTP 429")):
                # credits used up, or still rate-limited after the retries (a daily quota): every
                # later task would fail too, so stop without logging this one; --resume continues
                sys.exit("stopped at %s: %s" % (task["tid"], " ".join(stats["error"].split())[:300]))

            stats["passed"] = verify(dataset_dir, task["tid"], answer_path)
            stats["wall_s"] = time.perf_counter() - t0 - stats["paced_s"]
            stats["finished"] = round(time.time())
            if policy and stats["passed"] and not hit:
                with open(answer_path, encoding="utf-8") as f:
                    policy.add(task, json.load(f))  # index only verified answers
            log.write(json.dumps(stats) + "\n")
            log.flush()
            print("%s %-9s %s reused=%s req=%d tools=%d in_tok=%d %.1fs" % (
                task["tid"], args.config, "PASS" if stats["passed"] else "FAIL",
                stats["reused"], stats["requests"], stats["tool_calls"],
                stats["input_tokens"], stats["wall_s"]), flush=True)


if __name__ == "__main__":
    main()
