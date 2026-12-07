# songmap: time a song for agents

`songmap` turns a song and its lyric sheet into a map an agent can build on:

- the beat grid and bars;
- every lyric word's start and sung end, each with a confidence;
- a safe cut point between lines;
- a list of the words worth checking, each with a picture of the vocal.

It also gives an agent ways to "listen" without ears:
- a spectrogram, pitch and level picture of any stretch;
- a text view of the vocal level;
- a cut-point checker;
- an offset finder between two recordings.

It was built from what it took to sync the Sore Losers lyric video, where four approaches were tried
before one held up (see [How it was worked out](#how-it-was-worked-out)).

```bash
songmap map "song.mp3" --lyrics lyrics.txt --context "Fen, Mia, Greg"   # ~1 min for a 2:20 song
songmap look  song.songmap 44.7 46.5        # PNG -> Read it
songmap env   song.songmap 59.3 59.7        # the same as text, 20 ms rows
songmap cuts  song.songmap 59.42 71.90      # are these cut points safe?
songmap offset song.mp3 render.mp4          # how far the render's audio is shifted
songmap refine song.songmap                 # after editing overrides.json
songmap export song.songmap --format srt|ass|audacity|csv|words
songmap cutplan song.songmap --inst inst.mp3   # where a video cut to the music should cut
```

`cutplan` cuts at:
- lyric section starts;
- the second half of sections with 4+ lines;
- instrumental breaks;
- bars where the instrumental changes sound or lifts by 3 dB.

Each cut lands on the **frame of the real drum hit** in the instrumental, or on the lyric's first
word when it is within 2 frames, and never across a word. It writes `cuts.json`. On "Blue Light
Fades" it reproduces all 12 hand-tuned cuts frame for frame. A lyric-video build reads
`words.json` and `cuts.json` straight from the run folder.

## The method

**The lyric sheet is the text and the separated vocal is the clock.**

1. **Separate the vocal** with [stemsep](https://github.com/badwolf-ro/stemsep)
   (`stemsep music -s 2 -q best`), or pass a stem you already have with
   `--vocals`. A given stem is checked against the mix and shifted if its offset isn't zero. A full mix
   never gets transcribed: drums and guitars hide the sung words, so whole lines go missing.
2. **Beats:** beat_this on the mix. It writes beats, downbeats, BPM, meter, and the mix loudness per bar.
3. **Two independent word timings on the vocal:**
   - **WhisperX** (large-v3 + wav2vec2 word alignment). Its heard words are matched to the sheet in
     order (difflib). The sheet supplies the words and WhisperX only the times, so a mishearing ("Finn"
     for "Fen") doesn't matter.
   - **MMS forced alignment of the sheet itself** (torchaudio `MMS_FA`). A star token between lines
     absorbs anything the sheet doesn't have: spoken parts, ad-libs, intros.
4. **Decide each word:**
   - **Agree** within 50 ms: the time is their mean, confidence high.
   - **Differ** by more than 0.5 s: they are not on the same sound, and what WhisperX heard wins.
   - **Differ** by less: a confident MMS (score ≥ 0.2) wins. On Sore Losers it is right 96–99 % of
     the time. Otherwise the voice decides: the candidate nearest to where the voiced band (80–1500 Hz)
     comes in.
   - **MMS has lost its place:** its neighbours all disagree with WhisperX by more than 0.4 s, usually
     because a sheet line was never sung. MMS is dropped for that stretch.
   - **Out of gap:** a word that comes out of silence starts at its **vowel**. That is past an n-/m- hum,
     an R-/W- glide or a breathy s-/f- lead-in. This is the rule the hand audit used.
   - **Repeats:** a chorus line sung the same way twice gives an unsure word the sure take's time,
     shifted by the repeat's median offset. It applies only when the takes keep one offset (quartiles
     within 60 ms). A re-performed line, like the weekly rap's double-time verse 2, is left alone.
   - **Order:** when two words come out in the wrong order, the one with weaker evidence is re-inferred.
   - **Words with no time** are packed before the next sure word at a sung pace.
5. **Ends:** a word ends where its level drops 15 dB below its peak for 80 ms. That catches held notes
   (FOOLS is held for 3.7 s), capped at 3 s past the aligners' end so a reverb tail isn't counted, and
   never past the next word.
6. **Cuts:** between each pair of lines it suggests, in order of preference:
   1. a downbeat in the gap;
   2. a beat in the gap;
   3. the frame of the next line's first onset (a junction cut).
7. **Check:**
   - Every word that isn't high confidence, was moved off both aligners, or disagrees with its repeat
     gets a picture in `check/`, worst first, and a row in `report.md`.
   - Correct a word in `overrides.json` as `{"<line id>": {"<word index>": seconds}}`, then run
     `songmap refine` (it takes seconds and doesn't redo ASR).

## The lyric sheet

```
# comment
[Chorus]                      <- section (Suno's "[Verse 1: rapid-fire flow]" works too)
05_sore_losers | SORE LOSERS  <- optional "id | text"; ids carry through to words.json
On Halloween night            <- otherwise L001, L002, ...
Living it up (yeah)           <- (parentheses) are ad-libs and aren't timed
```

- **One line per lyric line, as it will appear on screen.** Repeats are written out again, each with
  its own id.
- **Words must be the sung words:** "Hit repeat —" in a sheet when it isn't sung shows up as "MMS lost
  its place".
- `unsung_heard` in `song.json` lists words WhisperX heard that the sheet lacks. Read it when the sheet
  might be incomplete.

## What a run writes (`<song>.songmap/` or `-o DIR`)

| file | what |
|---|---|
| `report.md` | tempo, counts, **words to check** (worst first, with pictures), lines with cut points, repeats that disagree |
| `song.json` | everything below in one file |
| `words.json` | `{line id: [start of each word]}`: drop-in for a lyric-video build |
| `words.txt`, `beats.txt` | Audacity label tracks (`D` = downbeat) |
| `check/*.png` | a picture of each word to check |
| `audio/mix.wav`, `audio/vocals.wav` | the decoded song and its vocal |
| `asr.json`, `mms.json`, `beats.json`, `env.npz` | cached stages: `refine` reuses them, `map --force` redoes them |
| `overrides.json` | yours: hand corrections, kept across `refine` |

`song.json` → `lines[]`:

- `{id, text, section, start, end, cut_after: {t, why, gap}, words[]}`
- each word is
  `{word, start, end, conf: high|medium|low, source: both|wx|mms|onset|repeat|inferred|override, wx, mms, mms_score, flags[]}`.

All times are **song seconds**, with 0 at the start of the song file. Convert to a timeline yourself;
`songmap offset` gives the shift.

## Reading a picture

The `look` and `check/` pictures have three panels:

1. **Spectrogram** of the vocal (or the `--mix`) up to 5 kHz. Formants show as bright horizontal bands,
   and plosive bursts as vertical lines.
2. **Pitch** as note names (pYIN). A legato word changes note, not loudness.
3. **Level** in dB, with each word's span shaded.

The marks on them:
- **Word starts:** green = sure, yellow = medium, red = check, with the word name at the top.
- **Aligner guesses:** blue v = WhisperX's guess, orange v = MMS's guess.
- **Beats:** dashed white lines; the thick ones are downbeats.

Judge a word by where its vowel comes in: the formant bands lighting up, the level rising, the pitch
line starting. A breathy s-/f-/h- in front doesn't count.

## Accuracy

`tests/eval_sore_losers.py RUN_DIR TRUTH_DIR` scores a run against the hand-audited Sore Losers timing.
That timing came from WhisperX first, then 26 words were re-timed by spectrogram, pitch and a second
aligner. The lyric sheet is in `tests/fixtures/`; the song and its hand timing are not in this repo.

| | within 2 frames (83 ms) |
|---|---|
| all 278 words | **270 (97.1 %)** |
| the 26 words the audit had to fix | **20** (plain WhisperX: 1) |

Of the 8 misses, 6 are in the check list (37 words with pictures). The two that aren't are NEON and
IF, where both aligners agree and both are late. They are legato words that change note without a gap. A pitch-change
flag was tried for them and dropped: it flagged dozens of correct words for every miss it caught.

The rap test (the weekly contest's "Nobody Ever Read The Book", with Suno's lead-vocal stem) has no hand
timing. It is the case that drove the "MMS lost its place", out-of-order and same-delivery rules: fast
re-performed verses, and a sheet line that isn't sung. Expect a long check list on fast rap: about a third
of its words.

## How it was worked out

On Sore Losers:

1. Qwen ASR on the full mix kept only part of the sung lyrics, and `--isolate` (made for speech) dropped
   the singing completely.
2. Whisper on the full mix, given the lyrics as context, still lost whole stretches.
3. Subtracting Suno's instrumental from the mix didn't give a clean vocal: the instrumental isn't
   sample-identical to the mix.
4. stemsep then WhisperX on the clean vocal worked: almost every word within 2 frames.
5. The audit pass caught the rest by ear-equivalents: a second aligner, onset and pitch curves, and a
   spectrogram per disputed word.

songmap automates steps 4 and 5. The beat grid (beat_this) was right from the start.

## Install

Needs [uv](https://docs.astral.sh/uv/) and an ffmpeg built with libsoxr on PATH (`ffmpeg -version`
lists `--enable-libsoxr`; the usual full builds have it). An NVIDIA GPU makes it fast. Without one
everything still runs, on the CPU, much slower.

| Platform | Install | Runs on |
|---|---|---|
| Linux or WSL2, NVIDIA GPU | `./setup.sh` | GPU (CUDA 12.8) |
| Windows, NVIDIA GPU | `setup.ps1` in PowerShell, then `songmap.cmd` | GPU (CUDA 12.8) |
| macOS 14+, Apple Silicon | `./setup.sh` | CPU |
| Linux or Windows without an NVIDIA GPU | the same scripts install CPU PyTorch | CPU |

Linux, WSL2 or macOS:

```bash
git clone https://github.com/badwolf-ro/songmap.git && cd songmap
./setup.sh                       # uv venv: python 3.12, torch 2.8, whisperx 3.8.6, beat_this, MMS (torchaudio)
ln -s "$PWD/songmap" ~/.local/bin/songmap   # optional: put it on PATH
ln -s "$PWD/skills/songmap" ~/.claude/skills/songmap   # optional: the Claude Code skill
```

Windows (PowerShell):

```powershell
git clone https://github.com/badwolf-ro/songmap.git; cd songmap
powershell -ExecutionPolicy Bypass -File .\setup.ps1
.\songmap.cmd --help                 # add this folder to PATH to run `songmap` from anywhere
New-Item -ItemType Junction -Path "$env:USERPROFILE\.claude\skills\songmap" -Target "$PWD\skills\songmap"   # optional: the skill
```

- **Force the CPU** on a machine with a GPU: `TORCH_BACKEND=cpu ./setup.sh` installs CPU PyTorch;
  `CUDA_VISIBLE_DEVICES=-1` runs an existing install on the CPU.
- **Git Bash on Windows** (what Claude Code uses there) runs the plain `songmap` script too, once this
  folder is on PATH: it finds the Windows venv by itself.
- **macOS** installs from `requirements-macos.lock`. It resolves, but hasn't been tried on a Mac yet.

`skills/songmap/` is a Claude Code skill: it tells an agent when to reach for songmap and the order
to work in (audio, lyric sheet, map, check the report, cuts, verify the render).

- **Vocal separation** uses the [stemsep](https://github.com/badwolf-ro/stemsep) CLI, which has its
  own venv (torch 2.11, which WhisperX's torch 2.8 can't share). Without stemsep, pass `--vocals`.
- **Models** download on first use: whisper large-v3 2.9 GB, the wav2vec2 aligner, MMS_FA 1.2 GB,
  beat_this. If WhisperX has already run on the machine, most are in the cache.
- **GPU:** one stage at a time, and it fits in 16 GB next to DaVinci Resolve.
- **Locks:** `requirements.lock` (Linux), `requirements-windows.lock` and `requirements-macos.lock` hold the
  same pins for each platform.
- **Pins:** `requirements.lock` is the frozen set and `requirements.in` the direct pins. Update with
  `LOCK=0 ./setup.sh`, which re-resolves and rewrites the lock.
