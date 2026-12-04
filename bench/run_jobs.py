#!/usr/bin/env python3
"""Run many bench.py jobs with a fixed pool of workers, each pinned to its own core.

Usage: python3 -I run_jobs.py --cores 2-25 --jobs jobs.txt
jobs.txt: one job per line: <field> <codec> <tag> <out.jsonl> [idx2 binary] [-- extra idx2 args...]
Lines whose (field, tag) already have results in out.jsonl are skipped.
"""
import argparse, json, os, queue, subprocess, sys, threading

B = os.path.dirname(os.path.abspath(__file__))


def parse_cores(s):
  out = []
  for part in s.split(","):
    if "-" in part:
      a, b = part.split("-")
      out += list(range(int(a), int(b) + 1))
    else:
      out.append(int(part))
  return out


def done(out, field, tag):
  if not os.path.exists(out):
    return False
  with open(out) as f:
    return any(json.loads(l).get("field") == field and json.loads(l).get("tag") == tag for l in f if l.strip())


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--cores", default="2-25")
  ap.add_argument("--jobs", required=True)
  args = ap.parse_args()
  cores = parse_cores(args.cores)
  q = queue.Queue()
  for line in open(args.jobs):
    line = line.strip()
    if not line or line.startswith("#"):
      continue
    head, _, extra = line.partition(" -- ")
    toks = head.split()
    field, codec, tag, out = toks[:4]
    binary = toks[4] if len(toks) > 4 else None
    if done(out, field, tag):
      continue
    q.put((field, codec, tag, out, binary, extra.strip()))
  print(f"{q.qsize()} jobs on {len(cores)} cores", flush=True)

  def worker(core):
    while True:
      try:
        field, codec, tag, out, binary, extra = q.get_nowait()
      except queue.Empty:
        return
      cmd = [sys.executable, "-I", os.path.join(B, "bench.py"), "--fields", field, "--codecs", codec,
             "--tag", tag, "--out", out, "--core", str(core)]
      if binary:
        cmd += ["--idx2", binary]
      if extra:
        cmd += ["--idx2-extra", extra]
      log = out.replace(".jsonl", "") + f".{tag}.{field.replace('/', '_')}.log"
      with open(log, "w") as lf:
        subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
      print(f"done {field} {tag} (core {core})", flush=True)

  ts = [threading.Thread(target=worker, args=(c,)) for c in cores]
  for t in ts:
    t.start()
  for t in ts:
    t.join()
  print("ALL_JOBS_DONE", flush=True)


if __name__ == "__main__":
  main()
