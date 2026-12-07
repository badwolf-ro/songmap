---
name: songmap
description: Time a song for a video with the songmap CLI - the beat grid and bars, every lyric word's start and sung end from the separated vocal, checked, plus where a video cut to the music should cut. Use for lyric videos, karaoke or word-by-word captions, syncing anything to a vocal, cutting a video on the drum hits, or checking that a render's audio lines up with the song. Triggers - "time the lyrics", "sync the words to the song", "lyric video", "karaoke", "word timing", "beat grid", "BPM", "cut to the music", "cut on the beat", "is the render in sync".
allowed-tools: Bash(songmap:*)
---

# songmap: time a song, then check it

`songmap` turns a song and its lyric sheet into a run folder an agent can build on. The rule
behind it: **the lyric sheet is the text and the separated vocal is the clock.** The full method
and every output file are in the repo's `README.md`; this skill is the order to work in.

If `songmap` isn't on PATH, it's the `songmap` script at the root of this repo (`songmap.cmd` on
Windows; install: `README.md`). An NVIDIA GPU makes it fast; without one it runs on the CPU, much
slower. The first run downloads about 5 GB of models.

## 1. Audio

- **Stems** (a vocal stem plus an instrumental, as Suno exports them): pass the vocal with
  `--vocals`. If there is no full mix, make one:
  `ffmpeg -i vocal.mp3 -i inst.mp3 -filter_complex amix=inputs=2:normalize=0 song.wav`.
- **Stems with unclear names** (both called "Lead Vocal", say): the instrumental is the one with far
  more low end. Compare
  `ffmpeg -i X -af lowpass=f=120,volumedetect -f null - 2>&1 | grep mean_volume` across the files,
  and tell the person which one you took as the vocal.
- **Full mix only:** songmap separates the vocal itself with
  [stemsep](https://github.com/badwolf-ro/stemsep). Without stemsep, get a vocal stem some other
  way. **Never time lyrics from the full mix:** drums and guitars hide the sung words and whole
  lines go missing.

## 2. Lyric sheet

- **The person's lyrics are the text.** If they haven't sent them, ask. Don't transcribe the song
  and call it the lyrics.
- **Format:**
  - one line per line as it will appear on screen;
  - `[Section]` tags (they drive the cut plan, so keep them);
  - optional `id | TEXT` to give a line a stable id;
  - repeats written out again, each with its own id.
- **Clean-up:**
  - drop stage directions;
  - `(parentheses)` are ad-libs and aren't timed.
- **Only sung words:** a sheet line that isn't sung (a spoken tag, a chant that isn't in the vocal
  stem) drags the aligner off. It shows up as `MMS lost its place` in the report. Take it out of the
  sheet and tell the person.

## 3. Map

```bash
songmap map song.wav --lyrics lyrics.txt [--vocals vocal.mp3] -o run/ [--context "Fen, Mia"]
```

- About a minute for a 2:20 song. Each stage is cached; `--force` redoes them.
- `--context` takes **names and rare words only**, never the lyrics. Whisper given the lyric as a
  prompt echoes it back instead of reporting what was sung.
- `--fps` (default 24) is the frame grid for the suggested cut between lines. `cutplan` and `cuts`
  take their own `--fps`.

## 4. Check before using the times

1. **Read `run/report.md`.** It has the tempo, the counts, and **words to check**, worst first,
   each with a picture in `run/check/`.
2. **Look at the worst pictures, not all of them.** On a song with a clean 2-stem vocal about 97 %
   of words land within 2 frames. The ones worth looking at disagree by more than 0.3 s. Fast rap
   gives a long list (about a third of its words).
3. **Judge a word by its vowel:**
   - It starts where its voiced sound comes in: formant bands lighting up, the level rising, the
     pitch line starting.
   - A breathy s-/f-/h- in front doesn't count, and neither does an n-/m- hum.
   - Marks on the picture:
     - final time: green = sure, yellow = medium, red = check;
     - aligner guesses: blue v = WhisperX, orange v = MMS;
     - beats: dashed lines, the thick ones downbeats.
4. **Zoom anywhere:**
   - `songmap look run/ T0 T1 [--mix] [--mark name=t]` prints a PNG path. Read the image.
   - `songmap env run/ T0 T1` gives the same window as text.
5. **Correct and refine:**
   - Put a fix in `run/overrides.json` as `{"<line id>": {"<word index>": seconds}}`. Word index
     counts from 0, split on spaces, so `LIGHT-YEARS` is one word. Then run `songmap refine run/`,
     which takes seconds.
   - A corrected sheet: `songmap refine run/ --lyrics lyrics.txt` re-runs the sheet aligner only.
6. **Check `unsung_heard` in `run/song.json`:** words that were sung but aren't in the sheet. Mention
   them to the person.
7. **Show the person the words you weren't sure of** and the ones you moved. Don't present the
   timing as final without saying what was checked.

## 5. Cuts (for a video cut to the music)

```bash
songmap cutplan run/ --inst inst.mp3        # writes run/cuts.json and prints time + reason per cut
songmap cuts run/ 12.5 37.4 --fps 24        # is a hand-picked cut safe?
```

- `cutplan` cuts at:
  - section starts;
  - the second half of sections with 4+ lines;
  - instrumental breaks;
  - bars where the instrumental changes sound (`--change`) or lifts by 3 dB (`--lift`).
- Each cut lands on the frame of the real drum hit, or on the lyric's first word when it is within
  2 frames. It never cuts across a sung word.
- **Show the person the cut table.** How the video is cut is their call.
- **Check every hand-made cut with `songmap cuts`:**
  - `LATE` means a word already started;
  - `inside` means it cuts through a held note.
  - `--offset` converts timeline times to song times.

## 6. Use the times, then verify the render

- **Song seconds:** all times are song seconds, with 0 at the start of the song file. Add your
  timeline offset yourself.
- **Files to build from:**
  - `words.json`: `{line id: [word starts]}`;
  - `song.json`: everything, including word ends, confidence and the suggested cut after each line;
  - `beats.json`;
  - `cuts.json`.
- **Exports:** `songmap export run/ --format srt|ass|audacity|csv|words`. `ass` is karaoke with
  per-word `\k` timing.
- **After rendering:** `songmap offset song.wav render.mp4` should read 0 ± 10 ms. Anything more
  and every word in the video is late or early by that much.
