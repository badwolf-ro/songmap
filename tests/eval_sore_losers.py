"""Score a songmap run against the hand-audited Sore Losers timing.

    python3 tests/eval_sore_losers.py RUN_DIR TRUTH_DIR

Truth = TRUTH_DIR/timing/words.json with TRUTH_DIR/review/timing_fixes.json on top (the 26 words
the audit moved by ear and spectrogram). Reports how many words land within 2 frames (83 ms) and,
separately, how the audited words fare - those are the ones plain WhisperX got wrong.
"""
import json
import sys
from pathlib import Path

if len(sys.argv) != 3:
    sys.exit(__doc__)
run, LV = Path(sys.argv[1]), Path(sys.argv[2])
raw = json.load(open(LV / "timing/words.json", encoding="utf-8"))
fix = json.load(open(LV / "review/timing_fixes.json", encoding="utf-8"))
truth = dict(raw, **fix)
got = json.load(open(run / "words.json", encoding="utf-8"))
song = json.load(open(run / "song.json", encoding="utf-8"))
look = lambda w: w["conf"] != "high" or any(f.startswith(("repeat", "moved", "taken")) for f in w["flags"])  # noqa: E731
conf = {l["id"]: ["look" if look(w) else "sure" for w in l["words"]] for l in song["lines"]}
TOL = 1 / 12
n = ok = 0
fixed_n = fixed_ok = fixed_raw_ok = 0
miss = []
for lid, ts in truth.items():
    if lid not in got or len(got[lid]) != len(ts):
        print("skip", lid)
        continue
    for k, t in enumerate(ts):
        d = got[lid][k] - t
        n += 1
        ok += abs(d) <= TOL
        moved = lid in fix and abs(fix[lid][k] - raw[lid][k]) > 1e-3
        if moved:
            fixed_n += 1
            fixed_ok += abs(d) <= TOL
            fixed_raw_ok += abs(raw[lid][k] - t) <= TOL
        if abs(d) > TOL:
            miss.append((lid, k, round(t, 3), got[lid][k], round(d, 3), conf[lid][k], "audited" if moved else ""))
print(f"all words: {ok}/{n} within 2 frames ({ok / n:.1%})")
print(f"audited words: songmap {fixed_ok}/{fixed_n}, plain WhisperX {fixed_raw_ok}/{fixed_n}")
flag = sum(1 for m in miss if m[5] == "look")
print(f"misses: {len(miss)}, of which in the check list (report.md + picture): {flag}")
for m in miss:
    print("  ", *m)
