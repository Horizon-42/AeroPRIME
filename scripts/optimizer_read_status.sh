#!/usr/bin/env bash
# Status of the optimizer's test reads: the chain that runs them (its unit and its log; the single-aircraft read's
# progress is in that log), then one multi-aircraft read (`./py -m optimization.traffic_optimization read`): is it running,
# how many windows are flown, the rate and a rough time left, the outcomes so far, the ledger claim and the log's tail.
#
#   scripts/optimizer_read_status.sh [<read dir>]      # default: the re-run's read of the real list (2026-11-16)
#   scripts/optimizer_read_status.sh outputs/optimization/POOLED/test_windows_it1000_20261116/augmented
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RERUN="$ROOT/outputs/optimization/POOLED/test_windows_it1000_20261116"
OUT="${1:-$RERUN/real}"
UNIT=optimizer-test-1116                 # the re-run's chain (outputs/optimization/POOLED/test_windows_it1000_20261116.run)
CHAIN_LOG="$RERUN.run/chain.log"
cd "$ROOT"

echo "== chain (unit $UNIT: $(systemctl --user is-active "$UNIT" 2>/dev/null || true))"
if [ -f "$CHAIN_LOG" ]; then
  grep "^== " "$CHAIN_LOG" | tail -n 3 || true
  grep "^optimizer: " "$CHAIN_LOG" | tail -n 1 | sed 's/^/single read: /' || true
else
  echo "no chain log at $CHAIN_LOG"
fi
[ -f "$OUT/config.json" ] || { echo -e "\n$OUT has no config.json yet: the read has not started"; exit 0; }

echo "== process"
ps -eo pid,etime,pcpu,rss,args | grep -E "[t]raffic_optimization(\.py)? read" | cut -c1-160 || echo "not running"
echo "solver workers: $(ps -eo args | grep -c '[t]raffic_optimization' || true)"

python3 - "$OUT" <<'EOF'
import collections, json, os, sys
from datetime import datetime, timezone
out = sys.argv[1]
config = json.load(open(os.path.join(out, "config.json")))
listing = json.load(open(config["windows"]))
total = len(listing["windows"])
wdir = os.path.join(out, "run", "windows")
done = [d for d in os.listdir(wdir) if os.path.exists(os.path.join(wdir, d, "window.json"))] if os.path.isdir(wdir) else []
start = datetime.fromisoformat(config["written_utc"])
elapsed = (datetime.now(timezone.utc) - start).total_seconds()
print(f"\n== progress  ({out})")
print(f"code {config['git']['head'][:7]} dirty={config['git']['dirty']}  jobs {config['jobs']}  started {start:%Y-%m-%d %H:%M} UTC")
print(f"{len(done)} / {total} windows ({100 * len(done) / total:.1f} %), {elapsed / 3600:.2f} h elapsed")
if done:
    rate = len(done) / elapsed
    print(f"{rate * 3600:.0f} windows/h -> about {(total - len(done)) / rate / 3600:.1f} h left (rough: windows differ in size)")
    if os.path.exists(os.path.join(out, "run", "readout.json")):   # FIXED_READOUT_FILE: the read is complete
        print("readout written: the read is complete")
    seen, flights, joint = set(), collections.Counter(), collections.Counter()
    for d in done:
        w = json.load(open(os.path.join(wdir, d, "window.json")))
        joint[(w["joint"] or {}).get("outcome")] += 1
        for r in w["results"]:
            key = (r["arr_airport"], r["id"], r["landing_time_utc"])
            if key in seen:
                continue
            seen.add(key)
            reason = r["reason"] or ""
            flights["solved" if r["status"] == "solved" else
                    "ETA solve failed" if "ETA solve" in reason else
                    "slot solve failed" if "slot solve" in reason else f"failed: {reason[:60]}"] += 1
    print(f"\n== distinct flights ({len(seen)}; a flight in several windows counted once)")
    for k, v in flights.most_common():
        print(f"  {v:5d}  {k}")
    print("== windows by joint outcome")
    for k, v in joint.most_common():
        print(f"  {v:5d}  {k}")
EOF

echo -e "\n== ledger claim"
LEDGER=outputs/learning/POOLED/instruction_language/v24_20261101.test_reads
LIST="$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['list'])" "$OUT/config.json")"
for f in "$LEDGER"/optimizer_windows_"$LIST"_*.json "$LEDGER"/optimizer_evaluate_*.json; do
  python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print(sys.argv[1].rsplit('/',1)[1][:60], '->', d['out'], '| spent', d.get('spent_utc','not yet'))" "$f"
done

LOG="$OUT.log"
if [ -f "$LOG" ]; then echo -e "\n== log tail ($LOG)"; tail -n 5 "$LOG"; fi
