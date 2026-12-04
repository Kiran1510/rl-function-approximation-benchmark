"""
Show the progress of a running scripts/run_experiments.py from its log.

Usage:
    python scripts/progress.py                 # one snapshot of results/run.log
    python scripts/progress.py --watch         # refresh every 30 s (Ctrl-C to stop)
    python scripts/progress.py --log other.log --watch 10

Progress is counted in episodes (each worker logs every 10% of its 20,000
episodes), so the bar moves in steps and is not a time estimate: DQN and
tile-coding seeds on the large representations take longer per episode.

It also checks that the run is alive: if no run_experiments.py process exists
and the log has no completion summary, it reports the run as STOPPED (resume
it with --resume); if the process is alive but the log has been silent for a
long time, it warns.
"""

import argparse
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROGRESS = re.compile(r"\[(\S+_seed\d+)\] episode\s+(\d+)/(\d+) \| avg score\s+([-\d.]+)")
DONE = re.compile(r"\[(\d+)/(\d+)\] (\S+_seed\d+) done in\s+([\d.]+) min \| final\(last 100\)=([-\d.]+)")
TASKS = re.compile(r"(\d+) tasks \(")
CONFIG_DONE = re.compile(r">> (\S+): ([-\d.]+) ± ([-\d.]+)")
SKIPPED = re.compile(r"SKIPPING (\S+) \(results exist\)")
RESUMED = re.compile(r"RESUMING (\S+): reusing finished seeds \[([\d, ]*)\]")
SILENT_WARN_MIN = 30   # longest expected gap between log lines is ~10-15 min


def run_alive() -> bool:
    """True if a run_experiments.py process is running on this machine."""
    try:
        out = subprocess.run(["pgrep", "-f", "run_experiments.py"],
                             capture_output=True, text=True)
        return bool(out.stdout.strip())
    except OSError:
        return True   # can't tell; don't raise a false alarm


def bar(frac: float, width: int = 40) -> str:
    filled = int(round(frac * width))
    return "█" * filled + "░" * (width - filled)


def snapshot(log_path: str) -> str:
    if not os.path.exists(log_path):
        return f"No log at {log_path} (has the run started?)"
    text = open(log_path, encoding="utf-8", errors="replace").read()

    m = TASKS.search(text)
    total = int(m.group(1)) if m else None
    latest, done, configs = {}, {}, []
    for name, ep, n, score in PROGRESS.findall(text):
        latest[name] = (int(ep), int(n), float(score))
    for _, _, name, minutes, score in DONE.findall(text):
        done[name] = (float(minutes), float(score))
    configs = CONFIG_DONE.findall(text)
    skipped = SKIPPED.findall(text)
    resumed = RESUMED.findall(text)

    running = {k: v for k, v in latest.items() if k not in done}
    if total:
        frac = (len(done) + sum(ep / n for ep, n, _ in running.values())) / total
    else:
        frac = 0.0

    lines = [
        f"Overall  {bar(frac)} {frac:6.1%}   "
        f"{len(done)}/{total or '?'} seeds done, {len(configs)} configs saved",
    ]
    if skipped or resumed:
        reused = sum(len([x for x in seeds.split(",") if x.strip()]) for _, seeds in resumed)
        lines.append(f"(resumed run: {len(skipped)} configs already complete, "
                     f"{reused} finished seeds reused; the bar covers the remaining tasks)")
    lines.append("")
    if running:
        lines.append("Running (last logged checkpoint):")
        for name, (ep, n, score) in sorted(running.items()):
            lines.append(f"  {name:<34} {bar(ep / n, 20)} {ep:>6}/{n}  avg score {score:6.2f}")
    if done:
        lines.append("")
        lines.append("Finished seeds:")
        for name, (minutes, score) in sorted(done.items()):
            lines.append(f"  {name:<34} {minutes:6.1f} min   final(last 100) {score:6.2f}")
    if configs:
        lines.append("")
        lines.append("Saved configurations (mean ± std over seeds, last 1,000 episodes):")
        for name, mean, std in configs:
            lines.append(f"  {name:<34} {float(mean):6.2f} ± {float(std):.2f}")
    silent_min = (time.time() - os.path.getmtime(log_path)) / 60
    if "EXPERIMENT SUMMARY" in text:
        lines.append("\nRun complete.")
    elif not run_alive():
        lines.append(f"\nSTOPPED: no run_experiments.py process is running and the run did not "
                     f"finish (log last written {silent_min:.0f} min ago). Restart it with "
                     f"--resume; finished seeds are kept.")
    elif silent_min > SILENT_WARN_MIN:
        lines.append(f"\nWARNING: the run is alive but the log has been silent for "
                     f"{silent_min:.0f} min.")
    if "Traceback" in text or "FAILED" in text:
        lines.append("\nWARNING: the log contains errors; check it for 'FAILED' or 'Traceback'.")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Progress of a run_experiments.py run")
    parser.add_argument("--log", default=os.path.join(ROOT, "results", "run.log"))
    parser.add_argument("--watch", nargs="?", const=30, type=int, metavar="SECONDS",
                        help="Refresh every SECONDS (default 30) until the run completes")
    args = parser.parse_args()

    if not args.watch:
        print(snapshot(args.log))
        return
    try:
        while True:
            out = snapshot(args.log)
            sys.stdout.write("\033[2J\033[H" + out + f"\n\n(refreshing every {args.watch} s, Ctrl-C to stop)\n")
            sys.stdout.flush()
            if "Run complete." in out or "STOPPED:" in out:
                break
            time.sleep(args.watch)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
