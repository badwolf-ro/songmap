"""songmap - time a song for agents: beats, bars, and every lyric word, checked.

    songmap map     SONG --lyrics LYRICS.txt [-o DIR] [--vocals STEM] [--context "Fen, Mia"]
    songmap refine  DIR                       # re-decide word times (after editing overrides.json)
    songmap look    DIR T0 T1 [--mix] [--mark name=t ...]     # PNG: spectrogram, level, pitch, words, beats
    songmap env     DIR T0 T1                 # the same window as text: level / onset / hiss bars
    songmap cuts    DIR T [T ...] [--file F] [--offset S] [--fps 24]   # are these cut points safe?
    songmap offset  A B                       # how far B is shifted against A (render vs song, stem vs mix)
    songmap cutplan DIR [--inst STEM]          # where a music-cut video should cut (drum hits, sections)
    songmap export  DIR --format srt|ass|audacity|csv|words

The method (worked out on the Sore Losers lyric video, see README.md):
the lyric sheet is the text and the separated vocal is the clock. The vocal is split off with
stemsep, then every sheet word gets two independent times - WhisperX (heard words matched to the
sheet) and MMS forced alignment of the sheet itself - and the vocal's own energy decides where the
two disagree. Repeated lines (choruses) are checked against each other, held notes get their real
end, every line junction gets a safe cut point, and every word it is unsure of gets a spectrogram
in check/ for an agent (or a person) to look at.
"""
from __future__ import annotations

import argparse
import difflib
import gc
import json
import math
import re
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message=".*torchcodec.*")
warnings.filterwarnings("ignore", category=SyntaxWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
HOP = 0.005          # envelope hop (s)
FRAME_TOL = 1 / 12   # 2 frames at 24 fps: the tolerance everything is judged by
AGREE = 0.05         # WhisperX and MMS within this -> trusted as is
MMS_MIN = 0.01       # below this an MMS time is noise (a whole line can collapse onto one frame)
import os
GAP_FRAC = float(os.environ.get("SM_GAP_FRAC", 0.9))     # how far up the rise counts as "in": the vowel, past an n-/m- hum or an R-/W- glide
GAP_DEPTH = float(os.environ.get("SM_GAP_DEPTH", 12))
GAP_FLOOR = float(os.environ.get("SM_GAP_FLOOR", -42))
MMS_STRONG = 0.2     # above this MMS alone is trusted (96-99 % within 2 frames on Sore Losers)

if os.name == "nt":
    # Windows without Developer Mode can't make symlinks, and huggingface_hub then copies files
    # into its cache instead. But it marks a cache folder "symlinks work" before its test has
    # finished, and it downloads in 8 threads: a second thread tries a real symlink and dies with
    # WinError 1314. Letting one probe finish before the next starts avoids that.
    import threading
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")   # copying is fine; the warning is noise
    from huggingface_hub import file_download as _hf_download
    _hf_probe, _hf_probe_lock = _hf_download.are_symlinks_supported, threading.Lock()

    def _probe_one_at_a_time(cache_dir=None):
        with _hf_probe_lock:
            return _hf_probe(cache_dir)

    _hf_download.are_symlinks_supported = _probe_one_at_a_time

_DEVICE = None


def device() -> str:
    """'cuda' when an NVIDIA GPU is usable, else 'cpu' (much slower). CUDA_VISIBLE_DEVICES=-1
    forces the CPU."""
    global _DEVICE
    if _DEVICE is None:
        import torch
        _DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        if _DEVICE == "cpu":
            print("songmap: no CUDA GPU - running on the CPU, which is much slower", file=sys.stderr, flush=True)
    return _DEVICE


# ------------------------------------------------------------------ small helpers

def say(*a):
    print(*a, file=sys.stderr, flush=True)


def die(msg):
    say(f"songmap: {msg}")
    sys.exit(1)


def load(path, sr, mono=True):
    """Decode with ffmpeg (soxr) to float32 at sr."""
    import numpy as np
    cmd = [FFMPEG, "-v", "error", "-nostdin", "-i", str(path), "-vn", "-map", "0:a:0",
           "-af", "aresample=resampler=soxr:precision=28", "-ar", str(sr)]
    cmd += ["-ac", "1"] if mono else []
    out = subprocess.run(cmd + ["-f", "f32le", "-"], capture_output=True)
    if out.returncode:
        die(f"ffmpeg could not decode {path}: {out.stderr.decode(errors='replace').strip()}")
    return np.frombuffer(out.stdout, dtype=np.float32).copy()


def free():
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def jsave(p, obj):
    Path(p).write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def r3(x):
    return None if x is None else round(float(x), 3)


def norm_word(w):
    """Sheet/heard word -> comparable token: lower case letters/apostrophes, numbers spelled out."""
    from num2words import num2words
    w = w.lower().replace("’", "'").replace("‘", "'")
    w = re.sub(r"(\d)[,.](\d{3})", r"\1\2", w)
    w = re.sub(r"\d+", lambda m: " " + num2words(int(m.group())) + " ", w)
    w = w.replace("-", " ")
    return re.sub(r"[^a-z' ]", "", w).replace("'", "").replace(" ", "")


def mms_word(w):
    from num2words import num2words
    w = w.lower().replace("’", "'")
    w = re.sub(r"(\d)[,.](\d{3})", r"\1\2", w)
    w = re.sub(r"\d+", lambda m: num2words(int(m.group())), w)
    return re.sub(r"[^a-z']", "", w)


# ------------------------------------------------------------------ lyrics

def parse_lyrics(path):
    """Lyric sheet -> lines. One line per lyric line (as it will appear on screen).
    `[Chorus]` sets the section; `# ...` is a comment; `id | TEXT` gives a line its own id;
    words in (parentheses) are ad-libs and are not timed."""
    lines, section, n = [], None, 0
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        m = re.fullmatch(r"\[(.+?)\]", s)
        if m:
            section = m.group(1).split(":")[0].strip()     # Suno: "[Verse 1: rapid-fire flow]"
            continue
        lid = None
        if "|" in s:
            lid, s = (x.strip() for x in s.split("|", 1))
        text = re.sub(r"\([^)]*\)", " ", s).strip()
        words = [w for w in text.split() if norm_word(w)]
        if not words:
            continue
        n += 1
        lines.append({"id": lid or f"L{n:03d}", "text": text, "section": section, "words": words})
    if not lines:
        die(f"no lyric lines in {path}")
    ids = [l["id"] for l in lines]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        die(f"duplicate line ids in {path}: {sorted(dup)}")
    return lines


# ------------------------------------------------------------------ stages

def stage_audio(song, run, vocals=None):
    import numpy as np
    a = run / "audio"
    a.mkdir(parents=True, exist_ok=True)
    mix = a / "mix.wav"
    if not mix.exists():
        say("audio: decoding the song")
        subprocess.run([FFMPEG, "-v", "error", "-y", "-i", str(song), "-vn", "-ac", "2", "-ar", "44100",
                        "-c:a", "pcm_s16le", str(mix)], check=True)
    voc = a / "vocals.wav"
    if voc.exists():
        return mix, voc
    if vocals:
        say("audio: using the given vocal stem; checking it lines up with the mix")
        off, conf = offset_between(mix, vocals)
        say(f"audio: stem offset {off * 1000:+.1f} ms (match {conf:.2f})")
        if conf < 0.3:
            say("audio: WARNING - the stem barely matches the mix; is it the same song/version?")
        filt = []
        if abs(off) > 0.002:
            filt = ["-af", f"adelay={int(round(off * 1000))}:all=1" if off > 0 else f"atrim=start={-off:.4f}"]
        subprocess.run([FFMPEG, "-v", "error", "-y", "-i", str(vocals), *filt, "-ar", "44100", "-c:a", "pcm_s16le",
                        str(voc)], check=True)
        jsave(a / "stem_offset.json", {"offset_s": r3(off), "match": round(conf, 3), "source": str(vocals)})
        return mix, voc
    stemsep = shutil.which("stemsep")      # the full path: on Windows that is stemsep.cmd
    if not stemsep:
        die("stemsep is not on PATH: install it, or pass --vocals STEM")
    say("audio: separating the vocal (stemsep music -s 2 -q best)")
    sep = a / "sep"
    subprocess.run([stemsep, "music", str(mix), "-s", "2", "-q", "best", "-o", str(sep)], check=True)
    found = sorted(sep.rglob("vocals.wav")) or sorted(p for p in sep.rglob("*.wav") if "voc" in p.name.lower())
    if not found:
        die(f"stemsep wrote no vocal stem in {sep}")
    shutil.copy(found[0], voc)
    return mix, voc


def stage_beats(mix, run):
    out = run / "beats.json"
    if out.exists():
        return jload(out)
    import numpy as np
    from beat_this.inference import Audio2Beats
    say("beats: beat_this")
    sr = 22050
    y = load(mix, sr)
    beats, downs = Audio2Beats(checkpoint_path="final0", device=device(), dbn=False)(y, sr)
    beats, downs = np.asarray(beats, float), np.asarray(downs, float)
    free()
    res = {"beats": [r3(b) for b in beats], "downbeats": [r3(d) for d in downs], "duration": r3(len(y) / sr)}
    if len(beats) > 2:
        ibi = np.diff(beats)
        res["bpm"] = round(60 / float(np.median(ibi)), 2)
        res["tempo_stability"] = round(float(1 - np.std(ibi) / np.mean(ibi)), 3)
    if len(downs) > 2:
        per = [int(((beats >= a) & (beats < b)).sum()) for a, b in zip(downs, downs[1:])]
        res["beats_per_bar"] = int(np.bincount(per).argmax())
    # bars: loudness of the mix per bar, a cheap section map
    rms = []
    edges = list(downs) + [len(y) / sr]
    for a, b in zip(edges, edges[1:]):
        seg = y[int(a * sr):int(b * sr)]
        rms.append(r3(20 * math.log10(float(np.sqrt((seg ** 2).mean())) + 1e-9)) if len(seg) else None)
    res["bars"] = [{"n": i + 1, "t": r3(d), "mix_db": rms[i]} for i, d in enumerate(downs)]
    jsave(out, res)
    (run / "beats.txt").write_text("".join(
        f"{b:.3f}\t{b:.3f}\t{'D' if any(abs(b - d) < 1e-3 for d in downs) else 'b'}\n" for b in beats), encoding="utf-8")
    return res


def stage_asr(voc, run, lang, context):
    out = run / "asr.json"
    if out.exists():
        return jload(out)
    import logging
    import whisperx
    whisperx.setup_logging(level="warning")
    for n in ("lightning", "lightning.pytorch", "lightning_fabric"):
        logging.getLogger(n).setLevel(logging.WARNING)
    say("asr: WhisperX large-v3 on the vocal stem")
    audio = load(voc, 16000)
    model = whisperx.load_model("large-v3", device(), compute_type="float16" if device() == "cuda" else "int8", language=lang,
                                asr_options={"initial_prompt": context} if context else None)
    res = model.transcribe(audio, batch_size=16)
    del model
    free()
    lang = res["language"]
    say("asr: aligning words (wav2vec2)")
    am, meta = whisperx.load_align_model(language_code=lang, device=device())
    al = whisperx.align(res["segments"], am, meta, audio, device(), return_char_alignments=False)
    del am
    free()
    words = [{"word": w["word"], "start": r3(w["start"]), "end": r3(w["end"]), "score": r3(w.get("score"))}
             for w in al["word_segments"] if "start" in w]
    obj = {"language": lang, "segments": [{"start": r3(s["start"]), "end": r3(s["end"]), "text": s["text"].strip()}
                                          for s in al["segments"]], "words": words}
    jsave(out, obj)
    return obj


def stage_mms(voc, run, lines):
    """MMS forced alignment of the lyric sheet itself. A star token between lines absorbs what the
    sheet does not have (spoken parts, ad-libs, intros)."""
    out = run / "mms.json"
    if out.exists():
        return jload(out)
    import numpy as np
    import torch
    import torchaudio
    from torchaudio.pipelines import MMS_FA as bundle
    say("mms: forced alignment of the lyric sheet")
    sr = bundle.sample_rate
    wav = torch.from_numpy(load(voc, sr))
    model = bundle.get_model(with_star=True).to(device()).eval()
    # emissions in 30 s chunks with 2 s context either side (memory stays flat on long songs)
    chunk, pad = 30 * sr, 2 * sr
    ems = []
    with torch.inference_mode():
        for s in range(0, len(wav), chunk):
            a, b = max(0, s - pad), min(len(wav), s + chunk + pad)
            em, _ = model(wav[a:b].unsqueeze(0).to(device()))
            em = em[0].cpu()
            fps = em.shape[0] / ((b - a) / sr)
            lo = int(round((s - a) / sr * fps))
            hi = lo + int(round((min(s + chunk, len(wav)) - s) / sr * fps))
            ems.append(em[lo:hi])
    em = torch.cat(ems)
    del model
    free()
    ratio = len(wav) / sr / em.shape[0]
    tok, aligner = bundle.get_tokenizer(), bundle.get_aligner()
    seq, owner = ["*"], [None]
    for li, l in enumerate(lines):
        for wi, w in enumerate(l["words"]):
            m = mms_word(w).replace("'", "")
            if m:
                seq.append(m)
                owner.append((li, wi))
        seq.append("*")
        owner.append(None)
    with torch.inference_mode():
        try:     # CTC forced alignment on the GPU: seconds, not minutes on a busy CPU
            spans = aligner(em.to(device()), tok(seq))
        except RuntimeError:
            spans = aligner(em, tok(seq))
    res = {}
    for o, sp in zip(owner, spans):
        if o is None:
            continue
        sc = sum(s.score * len(s) for s in sp) / max(1, sum(len(s) for s in sp))
        res[f"{o[0]}:{o[1]}"] = {"start": r3(sp[0].start * ratio), "end": r3(sp[-1].end * ratio), "score": round(sc, 3)}
    jsave(out, res)
    return res


def envelope(voc, run):
    """Vocal envelopes at 5 ms: level (dB), onset strength (spectral flux), hiss (>3 kHz dB) and
    voiced band (80-1500 Hz dB, which a breathy s-/f- lead-in barely moves)."""
    out = run / "env.npz"
    import numpy as np
    if out.exists():
        E = np.load(out)
        if "lb" in E.files:
            return {k: E[k] for k in E.files}
    import librosa
    say("env: vocal envelopes")
    sr = 22050
    hop = int(sr * HOP)
    y = load(voc, sr)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0]
    db = 20 * np.log10(rms + 1e-6)
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=hop))
    mel = librosa.feature.melspectrogram(S=S ** 2, sr=sr, n_mels=64)
    on = librosa.onset.onset_strength(S=librosa.power_to_db(mel), sr=sr, hop_length=hop, lag=2, max_size=3)
    f = librosa.fft_frequencies(sr=sr, n_fft=1024)
    hb = 20 * np.log10(S[f > 3000].mean(0) + 1e-6)
    lb = 20 * np.log10(S[(f > 80) & (f < 1500)].mean(0) + 1e-6)   # voiced energy (vowels, glides)
    n = min(len(db), len(on), len(hb), len(lb))
    t = np.arange(n) * hop / sr
    E = {"t": t, "db": db[:n], "on": on[:n] / (np.percentile(on, 99) + 1e-9), "hb": hb[:n], "lb": lb[:n]}
    np.savez(out, **E)
    return E


# ------------------------------------------------------------------ deciding the times

class Env:
    def __init__(self, E):
        import numpy as np
        self.np = np
        self.t, self.db, self.on, self.hb = E["t"], E["db"], E["on"], E["hb"]
        k = 5
        self.dbs = np.convolve(self.db, np.ones(k) / k, "same")
        self.lbs = np.convolve(E["lb"], np.ones(k) / k, "same")

    def ix(self, x):
        return int(min(max(self.np.searchsorted(self.t, x), 0), len(self.t) - 1))

    def onset(self, lo, cand, reach=0.30, frac=0.4):
        """Where the voice comes in for a word expected near `cand`: the quietest point of the voiced
        band between lo and just after cand, then the first frame that has risen `frac` of the way to
        the peak that follows. Searching only up to cand keeps a later dip (between syllables) from
        winning. Returns (time, depth dB, floor dB)."""
        np = self.np
        a, c = self.ix(lo), self.ix(cand + 0.03)
        if c - a < 3:
            return None, 0.0, 0.0
        v = a + int(np.argmin(self.lbs[a:c + 1]))
        e = self.ix(self.t[v] + reach)
        if e <= v + 1:
            return None, 0.0, 0.0
        pk = float(self.lbs[v:e].max())
        depth = pk - float(self.lbs[v])
        r = v + int(np.argmax(self.lbs[v:e] >= self.lbs[v] + frac * depth))
        return float(self.t[r]), depth, float(self.dbs[v])

    def sung_end(self, start, limit):
        """A word's real end: the level stays within 15 dB of its peak (and above -50 dB) until it
        drops for 80 ms, or the next word starts."""
        np = self.np
        a, b = self.ix(start), self.ix(limit)
        if b - a < 4:
            return limit
        pk = float(self.dbs[a:min(b, self.ix(start + 0.4))].max())
        thr = max(pk - 15, -50)
        quiet = self.dbs[a:b] < thr
        run = int(0.08 / HOP)
        for i in range(len(quiet) - run):
            if quiet[i:i + run].all():
                return float(self.t[a + i])
        return float(limit)


def decide(lines, asr, mms, E, overrides):
    """Every sheet word gets candidates (WhisperX via the sheet match, MMS) and a final start."""
    np_ = __import__("numpy")
    env = Env(E)
    flat = [(li, wi, w) for li, l in enumerate(lines) for wi, w in enumerate(l["words"])]
    sheet = [norm_word(w) for _, _, w in flat]
    heard = [w for w in asr["words"]]
    htok = [norm_word(w["word"]) for w in heard]
    wx = [None] * len(flat)
    sm = difflib.SequenceMatcher(None, sheet, htok, autojunk=False)
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            wx[blk.a + k] = heard[blk.b + k]
    # unequal replace blocks of the same length (misheard words: "Finn" for "Fen") still take the time
    for tag, a0, a1, b0, b1 in sm.get_opcodes():
        if tag == "replace" and a1 - a0 == b1 - b0:
            for k in range(a1 - a0):
                wx[a0 + k] = dict(heard[b0 + k], misheard=True)
    # where MMS has lost its place (a sheet line that is not sung drags it along), its neighbours all
    # disagree with what WhisperX heard by the same large margin: drop MMS there
    both = [(i, mms[f"{li}:{wi}"]["start"] - wx[i]["start"]) for i, (li, wi, _) in enumerate(flat)
            if wx[i] is not None and f"{li}:{wi}" in mms]
    lost = set()
    for i in range(len(flat)):
        near = sorted(both, key=lambda b: abs(b[0] - i))[:6]
        if len(near) >= 3 and abs(float(np_.median([d for _, d in near]))) > 0.4:
            lost.add(i)
    out = []
    prev = 0.0
    for i, (li, wi, w) in enumerate(flat):
        key = f"{li}:{wi}"
        x = wx[i]
        m = mms.get(key)
        c_wx = x["start"] if x else None
        c_mm = m["start"] if m and m["score"] >= MMS_MIN and i not in lost else None
        strong = bool(m) and m["score"] >= MMS_STRONG
        rec = {"word": w, "wx": c_wx, "mms": c_mm, "mms_score": m["score"] if m else None,
               "wx_end": x["end"] if x else None, "mms_end": m["end"] if c_mm is not None else None, "flags": []}
        if x and x.get("misheard"):
            rec["flags"].append(f"heard as '{x['word']}'")
        if i in lost:
            rec["flags"].append("MMS lost its place here")
        cands = [c for c in (c_wx, c_mm) if c is not None]
        lo = max(prev + 0.06, min(cands) - 0.30) if cands else 0
        if len(cands) == 2 and abs(c_wx - c_mm) <= AGREE:
            start, src, conf = (c_wx + c_mm) / 2, "both", "high"
        elif len(cands) == 2:
            rec["flags"].append(f"aligners differ {abs(c_wx - c_mm) * 1000:.0f} ms")
            if abs(c_wx - c_mm) > 0.5:   # not the same sound at all: what was heard wins
                start, src, conf = c_wx, "wx", "low"
            elif strong:      # a confident MMS is right ~96-99 % of the time (measured on Sore Losers)
                start, src, conf = c_mm, "mms", "medium"
            else:           # let the voice decide: the candidate nearest to where it comes in
                on, depth, _ = env.onset(lo, max(cands))
                rec["onset"] = r3(on)
                if on is not None and depth >= 6 and min(abs(on - c) for c in cands) <= 0.20:
                    start, src = on, "onset"
                else:
                    start, src = c_wx, "wx"
                conf = "medium" if abs(c_wx - c_mm) <= 0.15 else "low"
        elif cands:
            start = cands[0]
            src = "mms" if c_mm is not None else "wx"
            conf = "medium" if (src == "wx" or strong) else "low"
            rec["flags"].append("MMS unsure" if c_mm is None else "not heard by WhisperX")
        else:
            start, src, conf = None, "inferred", "low"
            rec["flags"].append("no time from either aligner")
        # a word that comes out of a gap starts where the voice comes in, even when the aligners agree
        if start is not None:
            on, depth, floor = env.onset(max(prev + 0.06, start - 0.25), start, frac=GAP_FRAC)
            if on is not None and depth >= GAP_DEPTH and floor < GAP_FLOOR and 0.04 <= start - on <= 0.20:
                rec["flags"].append(f"moved {(on - start) * 1000:+.0f} ms to where the voice comes in")
                start, src = on, src + "+onset"
        rec.update(start=start, source=src, conf=conf)
        if start is not None:
            prev = start
        out.append(rec)
    # order: a word timed before the word sung ahead of it. The one with weaker evidence loses its time
    # (and is inferred below) instead of dragging the stronger one later.
    rank = lambda r: {"both": 3, "wx": 2, "onset": 2, "mms": 1}.get(r["source"].split("+")[0], 0) + \
        (1 if r["conf"] == "high" else 0)  # noqa: E731
    for _ in range(3):
        last = None
        for i, r in enumerate(out):
            if r["start"] is None:
                continue
            if last is not None and r["start"] < out[last]["start"] + 0.02:
                weak = i if rank(r) < rank(out[last]) else last
                out[weak].update(start=None, source="inferred", conf="low")
                out[weak]["flags"].append("out of order, re-inferred")
                if weak == last:
                    last = i
                continue
            last = i
    # words with no time: packed before the next sure word at a sung pace (they lead into it),
    # or spread by letter count when the gap is short
    known = [i for i, r in enumerate(out) if r["start"] is not None]
    for i, r in enumerate(out):
        if r["start"] is None and known:
            a = max([k for k in known if k < i], default=None)
            b = min([k for k in known if k > i], default=None)
            if b is None:
                r["start"] = out[a]["start"] + 0.3 * (i - a)
            elif a is None:
                r["start"] = out[b]["start"] - 0.3 * (b - i)
            else:
                gap = out[b]["start"] - out[a]["start"]
                if gap / (b - a) > 0.6:
                    r["start"] = max(out[b]["start"] - 0.3 * (b - i), out[a]["start"] + 0.05 * (i - a))
                else:
                    tot = sum(len(out[k]["word"]) for k in range(a, b))
                    acc = sum(len(out[k]["word"]) for k in range(a, i))
                    r["start"] = out[a]["start"] + gap * acc / max(tot, 1)
    repeat_fill(lines, flat, out)
    # hand overrides: {"<line id>": {"<word index>": seconds}}
    for i, (li, wi, w) in enumerate(flat):
        o = overrides.get(lines[li]["id"], {}).get(str(wi))
        if o is not None:
            out[i].update(start=float(o), source="override", conf="high", flags=["set by hand"])
    # keep order: a word never starts before the previous one
    for i in range(1, len(out)):
        if out[i]["start"] < out[i - 1]["start"] + 0.02:
            out[i]["start"] = out[i - 1]["start"] + 0.02
            out[i]["flags"].append("pushed after the previous word")
    # ends: the sung end (held notes run long), never past the next word's start
    for i, r in enumerate(out):
        nxt = out[i + 1]["start"] if i + 1 < len(out) else r["start"] + 8
        ends = [e for e in (r["wx_end"], r["mms_end"]) if e is not None and e > r["start"]]
        env_end = env.sung_end(r["start"], nxt)
        cap = max(ends) + 3.0 if ends else r["start"] + 3.0    # a held note, not a reverb tail
        r["end"] = min(max(ends + [min(env_end, cap), r["start"] + 0.05]), nxt)
    # back into lines
    res, k = [], 0
    for l in lines:
        words = []
        for w in l["words"]:
            r = out[k]
            k += 1
            words.append({"word": w, "start": r3(r["start"]), "end": r3(r["end"]), "conf": r["conf"],
                          "source": r["source"], "wx": r3(r["wx"]), "mms": r3(r["mms"]),
                          "mms_score": r["mms_score"], "onset": r.get("onset"), "flags": r["flags"]})
        res.append({"id": l["id"], "text": l["text"], "section": l["section"],
                    "start": words[0]["start"], "end": words[-1]["end"], "words": words})
    return res


def same_delivery(d):
    """Two takes of a line are the same delivery (a chorus) when their sure words keep one offset:
    at least 3 words, quartiles within 60 ms, all within 200 ms. A re-performed line is not (the
    weekly rap verse 2 drifts 0.3 s along a line against verse 1)."""
    import numpy as np
    if len(d) < 3:
        return False
    q1, q3 = np.percentile(d, [25, 75])
    return (q3 - q1) <= 0.06 and (max(d) - min(d)) <= 0.20


def repeat_fill(lines, flat, out):
    """Choruses are sung to the same grid: a word the aligners are unsure of in one take takes its
    time from a sure take of the same line, shifted by the repeat's median offset."""
    import numpy as np
    pos, k = {}, 0
    for li, l in enumerate(lines):
        pos[li] = list(range(k, k + len(l["words"])))
        k += len(l["words"])
    groups = {}
    for li, l in enumerate(lines):
        groups.setdefault(" ".join(norm_word(w) for w in l["words"]), []).append(li)
    sure = lambda i: out[i]["conf"] in ("high", "medium") and out[i]["start"] is not None  # noqa: E731
    pairs, thin = [], []
    for idx in groups.values():
        for a in idx:
            for b in idx:
                if a != b:
                    d = [out[j]["start"] - out[i]["start"] for i, j in zip(pos[a], pos[b]) if sure(i) and sure(j)]
                    if same_delivery(d):
                        pairs.append((a, b, float(np.median(d))))
                    elif len(d) < 3:
                        thin.append((a, b))
    # a short line (too few sure words to prove itself) takes the offset of the chorus around it:
    # neighbouring lines (within 2) that repeat with one offset
    for a, b in thin:
        near = [o for x, y, o in pairs if abs(x - a) <= 2 and abs(y - b) <= 2]
        if len(near) >= 2 and max(near) - min(near) <= 0.1:
            pairs.append((a, b, float(np.median(near))))
    for a, b, off in pairs:
        near = [o for x, y, o in pairs if abs(o - off) < 1.0 and (x, y) != (a, b)] + [off]
        M = float(np.median(near))
        for i, j in zip(pos[a], pos[b]):
            if sure(i) and out[j]["conf"] == "low":
                guess = out[i]["start"] + M
                if out[j]["start"] is None or abs(out[j]["start"] - guess) > FRAME_TOL:
                    old = out[j]["start"]
                    out[j].update(start=guess, source="repeat", conf="medium")
                    out[j]["flags"].append(f"taken from {lines[a]['id']} {M:+.2f} s"
                                           + (f" (was {old:.2f})" if old is not None else ""))


def check_repeats(lines):
    """Lines sung more than once (choruses) should keep their word spacing. For each pair of
    occurrences, every word's offset is compared with the median offset of the whole repeat."""
    import numpy as np
    groups = {}
    for i, l in enumerate(lines):
        groups.setdefault(" ".join(norm_word(w["word"]) for w in l["words"]), []).append(i)
    pairs = []
    for idx in groups.values():
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                la, lb = lines[idx[a]], lines[idx[b]]
                d = [wb["start"] - wa["start"] for wa, wb in zip(la["words"], lb["words"])]
                sure = [wb["start"] - wa["start"] for wa, wb in zip(la["words"], lb["words"])
                        if wa["conf"] == "high" and wb["conf"] == "high"]
                if same_delivery(sure):
                    pairs.append((idx[a], idx[b], d))
    notes = []
    for ia, ib, d in pairs:
        line_off = float(np.median(d))
        # the repeat's offset: median over every pair whose line offset is close to this one
        near = [float(np.median(dd)) for _, _, dd in pairs if abs(float(np.median(dd)) - line_off) < 1.0]
        M = float(np.median(near)) if near else line_off
        for k, x in enumerate(d):
            if abs(x - M) > FRAME_TOL:
                for li in (ia, ib):
                    w = lines[li]["words"][k]
                    msg = f"repeat: {x - M:+.2f} s against the other take ({lines[ib if li == ia else ia]['id']})"
                    if msg not in w["flags"]:
                        w["flags"].append(msg)
                notes.append({"a": lines[ia]["id"], "b": lines[ib]["id"], "word": lines[ia]["words"][k]["word"],
                              "k": k, "offset": r3(x), "expected": r3(M)})
    return notes


def suggest_cuts(lines, beats, fps):
    """A safe cut between consecutive lines: a downbeat in the gap, else a beat in the gap, else the
    frame at (or just before) the next line's first sung onset."""
    B = beats.get("beats", [])
    D = set(beats.get("downbeats", []))
    for a, b in zip(lines, lines[1:]):
        g0, g1 = a["end"], b["start"]
        inside = [x for x in B if g0 <= x <= g1]
        downs = [x for x in inside if x in D]
        if downs:
            t, why = downs[-1], "downbeat in the gap"
        elif inside:
            t, why = inside[-1], "beat in the gap"
        else:
            t, why = math.floor(g1 * fps + 1e-6) / fps, "junction: the frame of the next line's first onset"
        a["cut_after"] = {"t": r3(t), "why": why, "gap": r3(g1 - g0)}


# ------------------------------------------------------------------ pictures

def draw(run, t0, t1, out, marks=(), use_mix=False, song=None):
    import librosa
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    src = run / "audio" / ("mix.wav" if use_mix else "vocals.wav")
    sr = 22050
    y = load(src, sr)[int(t0 * sr):int(t1 * sr)]
    if len(y) < 2048:
        die("window too short")
    S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=1024, hop_length=64)), ref=np.max)
    f = librosa.fft_frequencies(sr=sr, n_fft=1024)
    tt = t0 + np.arange(S.shape[1]) * 64 / sr
    f0, vflag, _ = librosa.pyin(y, fmin=70, fmax=900, sr=sr, frame_length=2048, hop_length=256)
    ft = t0 + librosa.times_like(f0, sr=sr, hop_length=256)
    rms = librosa.feature.rms(y=y, frame_length=512, hop_length=64)[0]
    fig, ax = plt.subplots(3, 1, figsize=(max(10, min(24, (t1 - t0) * 4)), 8.5), sharex=True,
                           gridspec_kw={"height_ratios": [4, 1.6, 1.3]})
    ax[0].pcolormesh(tt, f, S, vmin=-70, vmax=0, shading="auto", cmap="magma")
    ax[0].set_ylim(0, 5000)
    ax[0].set_ylabel("Hz")
    midi = librosa.hz_to_midi(np.where(vflag, f0, np.nan))
    ax[1].plot(ft, midi, color="tab:blue", lw=1.6)
    ok = midi[~np.isnan(midi)]
    if len(ok):
        lo_n, hi_n = int(np.floor(ok.min())) - 1, int(np.ceil(ok.max())) + 1
        ax[1].set_ylim(lo_n, hi_n)
        step = max(1, (hi_n - lo_n) // 6)
        ax[1].set_yticks(range(lo_n, hi_n + 1, step))
        ax[1].set_yticklabels([librosa.midi_to_note(n) for n in range(lo_n, hi_n + 1, step)], fontsize=7)
    ax[1].set_ylabel("note")
    ax[1].grid(alpha=0.3)
    ax[2].plot(t0 + np.arange(len(rms)) * 64 / sr, 20 * np.log10(rms + 1e-6), color="black", lw=0.8)
    ax[2].set_ylabel("dB")
    song = song or (jload(run / "song.json") if (run / "song.json").exists() else None)
    beats = jload(run / "beats.json") if (run / "beats.json").exists() else {}
    for b in beats.get("beats", []):
        if t0 <= b <= t1:
            dn = b in beats.get("downbeats", [])
            for x in ax:
                x.axvline(b, color="white" if x is ax[0] else "grey", lw=1.6 if dn else 0.6, ls="--", alpha=0.6)
    if song:
        for l in song["lines"]:
            for w in l["words"]:
                if not (t0 <= w["start"] <= t1):
                    continue
                col = {"high": "lime", "medium": "yellow", "low": "red"}[w["conf"]]
                for x in ax:
                    x.axvline(w["start"], color=col, lw=1.4)
                ax[0].text(w["start"] + 0.005, 4900, w["word"], color=col, fontsize=10, rotation=0,
                           va="top", fontweight="bold")
                ax[2].axvspan(w["start"], min(w["end"], t1), color=col, alpha=0.12)
                for k, c in (("wx", "deepskyblue"), ("mms", "orange")):
                    if w.get(k) is not None and t0 <= w[k] <= t1:
                        ax[0].plot([w[k]], [300 if k == "wx" else 150], marker="v", color=c, ms=8)
    for i, m in enumerate(marks):
        k, v = m.split("=")
        v = float(v)
        for x in ax:
            x.axvline(v, color="magenta", lw=1.2, ls=":")
        ax[0].text(v + 0.005, 4800 - (i % 3) * 400, k, color="magenta", fontsize=10)
    ax[2].set_xlim(t0, t1)
    ax[2].set_xticks(np.arange(math.ceil(t0 * 10) / 10, t1, 0.1 if t1 - t0 <= 6 else 0.5))
    ax[2].tick_params(axis="x", labelsize=7, rotation=90)
    ax[2].grid(alpha=0.3)
    ax[0].set_title(f"{'mix' if use_mix else 'vocal'} {t0:.2f}-{t1:.2f} s | word start: green sure, yellow "
                    f"medium, red check | v blue = WhisperX, v orange = MMS | dashed = beats, thick = downbeat",
                    fontsize=8, loc="left")
    plt.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=72)
    plt.close(fig)
    return out


# ------------------------------------------------------------------ outputs

def severity(w):
    """How likely the time is wrong: low conf first, then by how far the aligners disagree."""
    d = abs(w["wx"] - w["mms"]) if w.get("wx") is not None and w.get("mms") is not None else 0.3
    return {"low": 2, "medium": 1, "high": 0}[w["conf"]] + min(d, 1.0)


def needs_look(w):
    """Low and medium words, anything moved off both aligners, and repeats that disagree."""
    return w["conf"] != "high" or any(f.startswith(("repeat", "moved", "taken")) for f in w["flags"])


def write_outputs(run, song, max_checks=80):
    jsave(run / "song.json", song)
    jsave(run / "words.json", {l["id"]: [w["start"] for w in l["words"]] for l in song["lines"]})
    (run / "words.txt").write_text("".join(
        f"{w['start']:.3f}\t{w['end']:.3f}\t{w['word']}\n" for l in song["lines"] for w in l["words"]), encoding="utf-8")
    flagged = [(l, k, w) for l in song["lines"] for k, w in enumerate(l["words"]) if needs_look(w)]
    flagged.sort(key=lambda x: (-severity(x[2]), x[2]["start"]))
    chk = run / "check"
    if chk.exists():
        shutil.rmtree(chk)
    shots = {}
    for l, k, w in flagged[:max_checks]:
        t0 = max(0.0, w["start"] - 0.8)
        t1 = w["end"] + 0.5 if w["end"] - w["start"] < 3 else w["start"] + 2.5
        p = chk / f"{l['id']}_{k:02d}_{re.sub('[^A-Za-z0-9]', '', w['word'])}.png"
        draw(run, t0, t1, p, song=song)
        shots[(l["id"], k)] = p.relative_to(run)
    b = song["beats"]
    n = sum(len(l["words"]) for l in song["lines"])
    by = {c: sum(w["conf"] == c for l in song["lines"] for w in l["words"]) for c in ("high", "medium", "low")}
    md = [f"# songmap report: {song['song']}", "",
          f"- **Tempo:** {b.get('bpm')} BPM, {b.get('beats_per_bar')}/4, stability {b.get('tempo_stability')}; "
          f"{len(b.get('beats', []))} beats, {len(b.get('downbeats', []))} bars.",
          f"- **Words:** {n} sheet words in {len(song['lines'])} lines. Confidence: {by['high']} high "
          f"(WhisperX and MMS agree within {AGREE * 1000:.0f} ms), {by['medium']} medium, {by['low']} low.",
          f"- **Vocal:** {song['vocals']}.",
          "- All times are **song seconds** (0 = the start of the song file).", "",
          "## Words to check", "",
          "Each has a picture in `check/`: spectrogram of the vocal with the pitch line (cyan), the level, the "
          "beats, the final time (green/yellow/red line) and the two aligners' guesses (blue v WhisperX, orange "
          "v MMS). The rule: **a word starts where its voiced sound starts** (the vowel, or a glide L/W/R/M/N "
          "into it), not at a breathy fricative lead-in (s-, f-, h-). Correct a time in `overrides.json` "
          "(`{\"<line id>\": {\"<word index>\": seconds}}`) and run `songmap refine`.", "",
          "| line | # | word | final | WhisperX | MMS | why | picture |", "|---|---|---|---|---|---|---|---|"]
    for l, k, w in flagged:
        p = shots.get((l["id"], k), "")
        md.append(f"| {l['id']} | {k} | {w['word']} | {w['start']:.3f} | {w['wx'] if w['wx'] is not None else '-'} | "
                  f"{w['mms'] if w['mms'] is not None else '-'} | {'; '.join(w['flags'])} | {p} |")
    if not flagged:
        md.append("| - | | nothing flagged | | | | | |")
    md += ["", "## Lines", "", "| id | section | start | end | text | cut after |", "|---|---|---|---|---|---|"]
    for l in song["lines"]:
        c = l.get("cut_after")
        md.append(f"| {l['id']} | {l['section'] or ''} | {l['start']:.3f} | {l['end']:.3f} | {l['text']} | "
                  f"{(str(c['t']) + ' (' + c['why'] + ')') if c else ''} |")
    if song["repeats"]:
        md += ["", "## Repeats that disagree", "",
               "A repeated line drifting from its other take by more than 2 frames: one of the two is off. "
               "Look at both pictures.", "", "| line | other take | word | offset | expected |", "|---|---|---|---|---|"]
        for r in song["repeats"]:
            md.append(f"| {r['a']} | {r['b']} | {r['word']} | {r['offset']} | {r['expected']} |")
    (run / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def build_song(run):
    meta = jload(run / "meta.json")
    lines = parse_lyrics(run / "lyrics.txt")
    asr, mms, beats = jload(run / "asr.json"), jload(run / "mms.json"), jload(run / "beats.json")
    E = envelope(run / "audio" / "vocals.wav", run)
    ov = jload(run / "overrides.json") if (run / "overrides.json").exists() else {}
    res = decide(lines, asr, mms, E, ov)
    reps = check_repeats(res)
    suggest_cuts(res, beats, meta.get("fps", 24))
    song = {"song": meta["song"], "vocals": meta["vocals"], "fps": meta.get("fps", 24),
            "beats": {k: beats.get(k) for k in ("bpm", "beats_per_bar", "tempo_stability", "beats", "downbeats",
                                                 "bars", "duration")},
            "lines": res, "repeats": reps, "unsung_heard": unsung(asr, res)}
    write_outputs(run, song)
    return song


def unsung(asr, lines):
    """Heard words the sheet does not have (spoken lines, ad-libs): useful when the sheet is incomplete."""
    spans = [(l["start"] - 0.05, l["end"] + 0.05) for l in lines]
    return [w for w in asr["words"] if not any(a <= w["start"] <= b for a, b in spans)]


# ------------------------------------------------------------------ offset

def offset_between(a, b, sr=8000):
    """Seconds B lags A (positive: B's content comes later). Onset envelopes, then a fine pass."""
    import numpy as np
    import librosa
    ya, yb = load(a, sr), load(b, sr)
    hop = 40  # 5 ms
    ea = librosa.onset.onset_strength(y=ya, sr=sr, hop_length=hop)
    eb = librosa.onset.onset_strength(y=yb, sr=sr, hop_length=hop)
    ea, eb = (ea - ea.mean()) / (ea.std() + 1e-9), (eb - eb.mean()) / (eb.std() + 1e-9)
    n = 1 << int(math.ceil(math.log2(len(ea) + len(eb))))
    xc = np.fft.irfft(np.fft.rfft(eb, n) * np.conj(np.fft.rfft(ea, n)), n)
    lag = int(np.argmax(xc))
    if lag > n // 2:
        lag -= n
    conf = float(xc.max() / min(len(ea), len(eb)))
    coarse = lag * hop / sr
    # fine: raw-signal xcorr within +-10 ms on the loudest 20 s of A
    w = 20 * sr
    st = int(np.argmax(np.convolve(ya ** 2, np.ones(sr), "valid")[: max(1, len(ya) - w)]))
    seg = ya[st:st + w]
    best, bo = -1e9, 0
    for d in range(-80, 81):
        o = st + int(round(coarse * sr)) + d
        if o < 0 or o + len(seg) > len(yb):
            continue
        c = float(np.dot(seg, yb[o:o + len(seg)]))
        if c > best:
            best, bo = c, d
    return coarse + bo / sr, conf


# ------------------------------------------------------------------ commands

def cmd_map(a):
    song = Path(a.song).expanduser().resolve()
    if not song.exists():
        die(f"no such file: {song}")
    run = Path(a.out or f"{song.with_suffix('')}.songmap").expanduser().resolve()
    run.mkdir(parents=True, exist_ok=True)
    if a.force:
        for f in ("asr.json", "mms.json", "beats.json", "env.npz"):
            (run / f).unlink(missing_ok=True)
    shutil.copy(a.lyrics, run / "lyrics.txt")
    lines = parse_lyrics(run / "lyrics.txt")
    mix, voc = stage_audio(song, run, a.vocals)
    jsave(run / "meta.json", {"song": str(song), "vocals": "given stem: " + str(a.vocals) if a.vocals else
                              "stemsep music -s 2 -q best", "fps": a.fps, "lang": a.lang, "context": a.context})
    stage_beats(mix, run)
    stage_asr(voc, run, a.lang, a.context)
    stage_mms(voc, run, lines)
    s = build_song(run)
    summary(run, s)


def summary(run, s):
    n = sum(len(l["words"]) for l in s["lines"])
    low = sum(needs_look(w) for l in s["lines"] for w in l["words"])
    b = s["beats"]
    print(f"{run}\n  tempo {b.get('bpm')} BPM {b.get('beats_per_bar')}/4 | {len(s['lines'])} lines, {n} words, "
          f"{low} to check, {len(s['repeats'])} repeat mismatches\n"
          f"  read: {run / 'report.md'}\n  data: {run / 'song.json'} (also words.json, words.txt, beats.txt)")


def cmd_refine(a):
    run = Path(a.dir).expanduser().resolve()
    if a.lyrics:
        shutil.copy(a.lyrics, run / "lyrics.txt")
        (run / "mms.json").unlink(missing_ok=True)
        stage_mms(run / "audio" / "vocals.wav", run, parse_lyrics(run / "lyrics.txt"))
    summary(run, build_song(run))


def cmd_look(a):
    run = Path(a.dir).expanduser().resolve()
    out = Path(a.out) if a.out else run / "look" / f"{a.t0:.2f}-{a.t1:.2f}{'_mix' if a.mix else ''}.png"
    print(draw(run, a.t0, a.t1, out, a.mark or (), a.mix))


def cmd_env(a):
    import numpy as np
    run = Path(a.dir).expanduser().resolve()
    E = envelope(run / "audio" / "vocals.wav", run)
    env = Env(E)
    song = jload(run / "song.json") if (run / "song.json").exists() else {"lines": []}
    beats = jload(run / "beats.json") if (run / "beats.json").exists() else {}
    marks = []
    for l in song["lines"]:
        for w in l["words"]:
            marks.append((w["start"], w["word"].upper()))
            if w.get("wx") is not None:
                marks.append((w["wx"], "wx:" + w["word"]))
            if w.get("mms") is not None:
                marks.append((w["mms"], "mms:" + w["word"]))
    marks += [(b, "|D" if b in beats.get("downbeats", []) else "|b") for b in beats.get("beats", [])]
    for m in a.mark or ():
        k, v = m.split("=")
        marks.append((float(v), k))
    print("time     dB   level                                    onset                hiss  marks")
    for x in np.arange(a.t0, a.t1, a.step):
        i, j = env.ix(x), max(env.ix(x + a.step), env.ix(x) + 1)
        d, o, h = float(env.db[i:j].max()), float(env.on[i:j].max()), float(env.hb[i:j].max())
        m = " ".join(n for t, n in sorted(marks) if x - 1e-6 <= t < x + a.step - 1e-6)
        print(f"{x:7.2f} {d:6.1f} {'#' * max(0, int((d + 60) / 1.5)):40s} {'*' * int(min(o, 1.5) * 13):20s}"
              f" {h:6.1f} {m}")


def cmd_cuts(a):
    run = Path(a.dir).expanduser().resolve()
    song = jload(run / "song.json")
    beats = song["beats"]
    B = beats.get("beats", [])
    D = set(beats.get("downbeats", []))
    ts = list(a.times)
    if a.file:
        ts += [float(x.split()[0]) for x in Path(a.file).read_text(encoding="utf-8").split("\n") if x.strip() and not x.startswith("#")]
    words = [(l["id"], w) for l in song["lines"] for w in l["words"]]
    bad = 0
    for t in ts:
        s = t + a.offset
        nb = min(B, key=lambda b: abs(b - s)) if B else None
        bnote = f"nearest {'downbeat' if nb in D else 'beat'} {(s - nb) * 1000:+.0f} ms" if nb is not None else ""
        inside = [(lid, w) for lid, w in words if w["start"] < s < w["end"]]
        after = [(lid, w) for lid, w in words if 0 < s - w["start"] <= 0.25]
        if after:
            lid, w = after[-1]
            v = (f"LATE: {(s - w['start']) * 1000:.0f} ms after '{w['word']}' ({lid}) starts at {w['start']:.3f}; "
                 f"cut at {math.floor(w['start'] * a.fps + 1e-6) / a.fps - a.offset:.4f} instead")
            bad += 1
        elif inside and inside[-1][1]["end"] - s <= 0.12:
            lid, w = inside[-1]
            v = f"ok: in the last {(w['end'] - s) * 1000:.0f} ms of '{w['word']}' ({lid}), a junction cut"
        elif inside:
            lid, w = inside[-1]
            v = (f"inside '{w['word']}' ({lid}, sung {w['start']:.2f}-{w['end']:.2f}): cuts across a sung note; "
                 f"the junction is at {w['end']:.2f}")
            bad += 1
        else:
            v = "ok: between words"
        print(f"{t:9.4f}  (song {s:8.3f})  {bnote:28s} {v}")
    print(f"{len(ts)} cuts, {bad} to move")


def cmd_offset(a):
    off, conf = offset_between(a.a, a.b)
    print(f"{Path(a.b).name} lags {Path(a.a).name} by {off:+.4f} s ({off * 24:+.2f} frames at 24 fps, "
          f"{off * 25:+.2f} at 25), match {conf:.2f}")


# ------------------------------------------------------------------ cut plan

def cmd_cutplan(a):
    """Where a video cut by the music should cut: section starts, the second half of long sections,
    instrumental breaks and big changes in the instrumental, each moved to the real drum hit (the
    strongest percussive onset of the instrumental within 80 ms of the downbeat) on the frame where
    it is heard. A lyric line's first word within 2 frames of the hit wins. No cut crosses a word."""
    import librosa
    import numpy as np
    run = Path(a.dir).expanduser().resolve()
    song = jload(run / "song.json")
    beats = song["beats"]
    B, D = np.array(beats["beats"]), np.array(beats["downbeats"])
    fps = a.fps
    inst = Path(a.inst) if a.inst else next((p for p in (run / "audio" / "sep").rglob("*.wav")
                                             if "voc" not in p.name.lower()), run / "audio" / "mix.wav") \
        if (run / "audio" / "sep").exists() else run / "audio" / "mix.wav"
    say(f"cutplan: hits from {inst}")
    sr, hop = 22050, 110
    y = load(inst, sr)
    _, yp = librosa.effects.hpss(y)
    on = librosa.onset.onset_strength(y=yp, sr=sr, hop_length=hop)
    on = on / (np.percentile(on, 99.5) + 1e-9)
    t = librosa.frames_to_time(np.arange(len(on)), sr=sr, hop_length=hop)
    pk = librosa.util.peak_pick(on, pre_max=10, post_max=10, pre_avg=40, post_avg=40, delta=0.15, wait=20)
    P, W = t[pk], on[pk]
    lines = song["lines"]
    firsts = [l["words"][0]["start"] for l in lines]
    # bar-to-bar change of the instrumental (mfcc + chroma), for sections the lyrics do not mark
    S = np.abs(librosa.stft(y, hop_length=512))
    tf = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=512)
    mf = librosa.feature.mfcc(S=librosa.power_to_db(librosa.feature.melspectrogram(S=S ** 2, sr=sr)), n_mfcc=13)
    ch = librosa.feature.chroma_stft(S=S, sr=sr)
    edges = list(D) + [len(y) / sr]
    feat = [np.concatenate([mf[:, (tf >= x0) & (tf < x1)].mean(1) / 50, ch[:, (tf >= x0) & (tf < x1)].mean(1)])
            if ((tf >= x0) & (tf < x1)).any() else np.zeros(25) for x0, x1 in zip(edges, edges[1:])]
    nov = np.array([0.0] + [float(np.linalg.norm(feat[i] - feat[i - 1])) for i in range(1, len(feat))])

    plan = []   # (time near which to cut, why, kind)
    secs = []
    for i, l in enumerate(lines):
        if i == 0 or l["section"] != lines[i - 1]["section"]:
            secs.append([l["section"], i])
    for si, (name, i0) in enumerate(secs):
        i1 = secs[si + 1][1] if si + 1 < len(secs) else len(lines)
        plan.append((firsts[i0], f"{name or 'section'} starts ({lines[i0]['id']})", "line", i0))
        if i1 - i0 >= 4:
            h = i0 + (i1 - i0) // 2
            plan.append((firsts[h], f"{name or 'section'}, second half ({lines[h]['id']})", "line", h))
        gap_end = firsts[i1] if i1 < len(lines) else beats.get("duration") or edges[-1]
        if gap_end - lines[i1 - 1]["end"] >= 2 * float(np.median(np.diff(D))):
            dn = [d for d in D if lines[i1 - 1]["end"] + 0.03 <= d < gap_end - 1.0]
            if dn:
                plan.append((dn[0], f"instrumental after {name or 'section'}", "beat", None))
    med = float(np.median(nov[1:])) if len(nov) > 1 else 0
    for k in range(1, len(D)):
        if nov[k] >= a.change * med and D[k] > 3.0:
            plan.append((float(D[k]), f"the music changes (bar change {nov[k] / med:.1f}x)", "beat", None))
    # a lift: a bar clearly louder than the 4 bars before it (a solo peak, a final chorus)
    bars = beats.get("bars") or []
    for k in range(4, len(bars)):
        prev = [x["mix_db"] for x in bars[k - 4:k] if x["mix_db"] is not None]
        if bars[k]["mix_db"] is not None and prev and bars[k]["mix_db"] - float(np.mean(prev)) >= a.lift:
            plan.append((float(bars[k]["t"]), f"the music lifts (+{bars[k]['mix_db'] - float(np.mean(prev)):.1f} dB)", "beat", None))
    plan.sort(key=lambda x: (x[2] != "line", x[0]))   # lyric-led cuts claim their spot first

    def hit_near(x, lo=None, hi=None):
        cand = [(p, w) for p, w in zip(P, W) if (lo if lo is not None else x - 0.08) <= p <= (hi if hi is not None else x + 0.08)]
        return max(cand, key=lambda c: c[1])[0] if cand else None

    cuts = [{"t": 0.0, "hit": 0.0, "why": "start"}]
    for x, why, kind, li in plan:
        if kind == "line":
            lo = lines[li - 1]["end"] if li > 0 else max(0.0, x - 4)
            hi = x + 0.05
            on_down = [d for d in D if lo <= d <= hi - 0.15]
            on_beat = [b for b in B if lo <= b <= hi - 0.35]
            base = on_down[-1] if on_down else (on_beat[-1] if on_beat else hi - 0.05)
            hit = hit_near(base) or base
        else:
            hit = hit_near(x) or x
        w = [f for f in firsts if abs(f - hit) <= 2 / fps]
        if w:
            hit, why = w[0], why + " + first word"
        inside = [l for l in lines for wd in l["words"] if wd["start"] + 0.02 < hit < wd["end"] - 0.12]
        if inside:
            continue
        tt = math.floor(hit * fps + 1e-6) / fps
        if any(abs(tt - c["t"]) < a.min_gap for c in cuts):
            continue
        cuts.append({"t": round(tt, 4), "hit": r3(hit), "why": why})
    cuts.sort(key=lambda c: c["t"])
    jsave(run / "cuts.json", cuts)
    for c in cuts:
        m, s_ = divmod(c["t"], 60)
        print(f"{int(m)}:{s_:05.2f}  {c['t']:9.4f}  {c['why']}")
    print(f"{len(cuts)} cuts -> {run / 'cuts.json'}")


def ass_time(t):
    h, r = divmod(max(t, 0), 3600)
    m, s = divmod(r, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def srt_time(t):
    h, r = divmod(max(t, 0), 3600)
    m, s = divmod(r, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int(round((s % 1) * 1000)):03d}"


def cmd_export(a):
    run = Path(a.dir).expanduser().resolve()
    song = jload(run / "song.json")
    L = song["lines"]
    if a.format == "srt":
        txt = "".join(f"{i + 1}\n{srt_time(l['start'])} --> {srt_time(l['end'])}\n{l['text']}\n\n" for i, l in enumerate(L))
        p = run / "lyrics.srt"
    elif a.format == "ass":
        head = ("[Script Info]\nScriptType: v4.00+\nPlayResX: 1920\nPlayResY: 1080\n\n[V4+ Styles]\nFormat: Name, "
                "Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, "
                "StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, "
                "MarginV, Encoding\nStyle: Default,Arial,64,&H00FFFFFF,&H0080FFFF,&H00000000,&H64000000,-1,0,0,0,100,100,"
                "0,0,1,3,0,2,60,60,80,1\n\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, "
                "Effect, Text\n")
        ev = []
        for l in L:
            ks = "".join(f"{{\\k{max(1, int(round(((l['words'][i + 1]['start'] if i + 1 < len(l['words']) else w['end']) - w['start']) * 100)))}}}{w['word']} "
                         for i, w in enumerate(l["words"]))
            ev.append(f"Dialogue: 0,{ass_time(l['start'] - 0.3)},{ass_time(l['end'] + 0.3)},Default,,0,0,0,,{ks.strip()}")
        txt, p = head + "\n".join(ev) + "\n", run / "lyrics.ass"
    elif a.format == "audacity":
        txt = "".join(f"{w['start']:.3f}\t{w['end']:.3f}\t{w['word']}\n" for l in L for w in l["words"])
        p = run / "words_audacity.txt"
    elif a.format == "csv":
        txt = "line,section,k,word,start,end,conf,source\n" + "".join(
            f"{l['id']},{l['section'] or ''},{k},\"{w['word']}\",{w['start']},{w['end']},{w['conf']},{w['source']}\n"
            for l in L for k, w in enumerate(l["words"]))
        p = run / "words.csv"
    else:
        txt, p = json.dumps({l["id"]: [w["start"] for w in l["words"]] for l in L}, indent=1), run / "words.json"
    p.write_text(txt, encoding="utf-8")
    print(p)


def main():
    ap = argparse.ArgumentParser(prog="songmap", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("map", help="time a song: beats, bars, every lyric word (cached per stage)")
    m.add_argument("song")
    m.add_argument("--lyrics", required=True, help="lyric sheet: one line per line, [Section] tags, 'id | text'")
    m.add_argument("-o", "--out", help="run folder (default: <song>.songmap next to the song)")
    m.add_argument("--vocals", help="a vocal stem you already have (Suno, etc.) instead of stemsep")
    m.add_argument("--context", help="names and rare words to help WhisperX spell them")
    m.add_argument("-l", "--lang", default="en")
    m.add_argument("--fps", type=float, default=24)
    m.add_argument("--force", action="store_true", help="redo beats, ASR, MMS and envelopes")
    m.set_defaults(fn=cmd_map)
    r = sp.add_parser("refine", help="re-decide times from the cached analysis + overrides.json")
    r.add_argument("dir")
    r.add_argument("--lyrics", help="a corrected lyric sheet (re-runs MMS only)")
    r.set_defaults(fn=cmd_refine)
    lk = sp.add_parser("look", help="PNG of a window: spectrogram, pitch, level, words, beats")
    lk.add_argument("dir")
    lk.add_argument("t0", type=float)
    lk.add_argument("t1", type=float)
    lk.add_argument("--mix", action="store_true", help="the full mix instead of the vocal")
    lk.add_argument("--mark", nargs="*", help="extra marks name=seconds")
    lk.add_argument("-o", "--out")
    lk.set_defaults(fn=cmd_look)
    e = sp.add_parser("env", help="text view of the vocal level/onsets in a window")
    e.add_argument("dir")
    e.add_argument("t0", type=float)
    e.add_argument("t1", type=float)
    e.add_argument("--step", type=float, default=0.02)
    e.add_argument("--mark", nargs="*")
    e.set_defaults(fn=cmd_env)
    c = sp.add_parser("cuts", help="check cut points against sung words and beats")
    c.add_argument("dir")
    c.add_argument("times", nargs="*", type=float)
    c.add_argument("--file")
    c.add_argument("--offset", type=float, default=0.0, help="song time = given time + offset")
    c.add_argument("--fps", type=float, default=24)
    c.set_defaults(fn=cmd_cuts)
    o = sp.add_parser("offset", help="how far recording B is shifted against A")
    o.add_argument("a")
    o.add_argument("b")
    o.set_defaults(fn=cmd_offset)
    cp = sp.add_parser("cutplan", help="cut points for a video cut by the music (drum hits, lyric sections)")
    cp.add_argument("dir")
    cp.add_argument("--inst", help="instrumental stem (default: stemsep's, else the mix)")
    cp.add_argument("--fps", type=float, default=24)
    cp.add_argument("--change", type=float, default=2.2, help="bar change vs median that counts as a new section")
    cp.add_argument("--lift", type=float, default=3.0, help="dB louder than the 4 bars before = a cut")
    cp.add_argument("--min-gap", type=float, default=3.0, help="no two cuts closer than this (s)")
    cp.set_defaults(fn=cmd_cutplan)
    x = sp.add_parser("export", help="srt | ass (karaoke) | audacity | csv | words")
    x.add_argument("dir")
    x.add_argument("--format", required=True, choices=["srt", "ass", "audacity", "csv", "words"])
    x.set_defaults(fn=cmd_export)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
