# Speech to item: Whisper + the item picker (2026-12-20, Colab)

The 100 test sentences of `experiments/phrases.py` were spoken by a synthetic
voice (facebook/mms-tts-eng, one clear adult voice, median 2.2 s per
sentence), then transcribed by Whisper (English-only models, transformers
pipeline, CPU, 2 threads), then passed to the item picker. They were run
clean and with white noise at 10 dB SNR, a stand-in for a loud TV or a fan.

**No real person's voice was used, least of all an older person's.** Slow,
quiet or slurred speech will do worse than this. Treat it as a best case.

The run was on Colab's 2-core Xeon CPU, which runs these models at about the
laptop's speed (MiniLM 19 ms there against 21 ms here). "Wrong" uses the
experiment's combining rule, which is looser than the shipped one (see below).

| Whisper | Size | Word error, clean / noisy | Right item of 100, clean / noisy | Wrong item | Per sentence (median) | Raspberry Pi 5, estimated |
|---|---|---|---|---|---|---|
| none (typed text) | | 0% | 82 | 1 | | |
| **tiny.en** | 39M | 10.1% / 13.4% | 77 / 75 | 1 / 0 | **1.6 s** | 3-7 s |
| base.en | 74M | 8.8% / 14.3% | 80 / 79 | 1 / 1 | 3.7 s | 7-15 s |
| small.en | 244M | runaway on one clip / not finished | 80 / - | 2 / - | 13.8 s | 30-55 s |

- **Speech costs little accuracy.** Tiny loses 5 items of 82 against typed
  text, and those become "asked back", not wrong answers.
- **Every "wrong" in the tiny and base rows is one sentence:** "the remote is
  on the table, don't worry". The shipped assistant does not get this wrong.
  The words name the remote without asking for it, so it asks "Are you
  looking for the TV remote?". Re-scored with the shipped rule on typed text,
  all 100 sentences: **83 right, 0 wrong, 17 asked back.**
- **small.en is out.** It is 8x slower than tiny. On one clip it fell into
  Whisper's known repetition loop (177 s, hundreds of repeated words), which
  is where the 454% word error comes from. It also misheard "have you seen my
  specs" into a phone request.
- **Speed is the real problem.** Even tiny takes 1.6 s for a 2 s sentence,
  roughly 3-7 s on a Pi (estimated, see ITEM_PICKER.md). These are the
  transformers library's timings. The faster-whisper (CTranslate2, int8)
  engine is commonly several times faster on CPUs. It is not measured here,
  because it needs installing.

## Not measured

- Real voices: older speakers, accents, a microphone across the room.
- Real room noise and echo; white noise is only a stand-in.
- faster-whisper or whisper.cpp.
- Anything on a Raspberry Pi.
- Whether a wake word works.

## Local follow-up on 22 December

The [local benchmark](local_voice.json) used Faster Whisper base on CPU
with INT8, two threads and voice activity detection. Windows David and Zira
alternated across 100 synthetic sentences. The median transcription time
was 1.69 seconds under concurrent load. This excludes synthesis, model
startup and intent resolution.

## Revised intent replay and speech output

The [intent replay](route_replay.json) reuses those transcripts to compare the
updated routing rules and MiniLM. It produced 59 correct suggestions for 70
requests, with 11 missed requests. It correctly left all 30 non-requests
without an item suggestion.

The [speech output comparison](voice_output.json) used six assistant and rover
replies totaling 63 words per voice. Faster Whisper made one word error per
voice setting. Windows David and Zira produced roughly 165–167 words per
minute. Piper Lessac produced roughly 246 at normal speed and 239 at 0.9.
Median generation time was 0.48–0.65 seconds for Windows and 1.76–1.83 seconds
for Piper, including process startup. This is a synthetic transcription check.
Listening tests with the intended users are still open. Windows remains the
default voice and Piper is available as an offline option.

### Follow-up on intent and trip cancellation

Adding common object names and narrow rules for indirect descriptions raised
the synthetic transcript replay from 59 to 64 correct suggestions out of 70
requests. All 30 non-requests still produced no item suggestion. The six misses
remain in [the replay report](route_replay.json). Ambiguous transcripts such as
“I can't find my classes” still receive no item suggestion.

On 30 additional scripted text cases, the assistant correctly suggested 14 of
15 requested objects and abstained on all 15 non-requests. The missed request
described a door lock without explicitly asking where the item was. See
[the extra text cases](fresh_intent.json).

The recorded command “Stop, please” was transcribed during a simulated trip
at 2.0 seconds. The rover stopped short of its destination without an arrival
announcement. Live microphone capture during motion still needs testing on
the intended device.

Of 70 actual item requests, the assistant suggested the correct item for
confirmation 56 times and missed 14 requests. Of 30 non-requests, it
abstained 28 times and asked about two items mentioned in statements.
Both statements were transcribed correctly. One mentioned a daughter
phoning later and one said the remote was on the table. Neither received
a location or a mission. This test measures first-turn suggestions with an
empty location database. It does not measure user confirmation behavior.

Run from the assistant directory in PowerShell with the existing models.

```powershell
$env:PYTHONPATH = "..\Project-Alzheimer"
..\Project-Alzheimer\.venv\Scripts\python.exe -m experiments.local_voice --speech-python ..\.venv-speech\Scripts\python.exe
```
