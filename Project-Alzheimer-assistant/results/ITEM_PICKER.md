# Which item is the person asking for? (2026-12-20)

`experiments/item_picker.py` on `experiments/phrases.py`: 100 hand-written
English sentences, split in half. Each picker's confidence threshold was tuned
on one half; the table scores the other 46. The sentences were written before
any model ran. They are not from real users or real speech-to-text.

"Wrong" means a wrong item named, or an item named when none was wanted. It is
the number that matters: asking back costs a moment, a wrong item sends the
person searching. "+ word list" means the model picks and the word list
(`assistant/intent.py`) cross-checks: a "found it / never mind" cancels, and
when both name different items the assistant asks.

| Picker | Size | Alone: correct / wrong / asked | + word list: correct / wrong / asked | Per sentence, laptop CPU, 4 threads | Raspberry Pi 5, estimated |
|---|---|---|---|---|---|
| Word list | none | 30 / 0 / 16 | (same) | < 1 ms | < 1 ms |
| **all-MiniLM-L6-v2** | 22M, 91 MB | 37 / 1 / 8 | **41 / 0 / 5** | **21 ms** | 40-80 ms |
| bge-small-en-v1.5 | 33M, 133 MB | 34 / 1 / 11 | 39 / 0 / 7 | 59 ms | 120-240 ms |
| Qwen2.5-0.5B-Instruct, prompt 1 | 494M, 988 MB | 17 / 0 / 29 | 31 / 0 / 15 | ~2.5 s * | 5-10 s |
| Qwen2.5-0.5B-Instruct, prompt 2 | same | 18 / 0 / 28 | 30 / 0 / 16 | ~2.5 s * | 5-10 s |

\* Qwen ran on Colab's CPU (2-core Xeon), because downloading it here would
have taken hours. It took 2084 ms per sentence there. On the same Colab CPU,
MiniLM took 19 ms against 21 ms on this laptop, and bge-small 42 ms against
59 ms, so the laptop figure is scaled from Colab's. Word list, MiniLM and
bge-small scored identically on both machines.

**Pi estimate.** Geekbench 6: Raspberry Pi 5 about 764 single-core and 1604
multi-core; this laptop's i5-1135G7 about 1395 and 3894. That is a 2-2.5x
gap, widened to 2-4x for neural networks, which use this CPU's wider vector
instructions. It is not a measurement on a Pi.

## What the numbers say

- **MiniLM plus the word list wins.** It answers many indirect requests
  ("I want to change the channel, where is the thing for the TV" -> remote),
  makes no wrong picks, and costs about 20 ms. When it is less sure ("I can't
  read the newspaper, where are my reading things": glasses ranked first, but
  at 0.31 against the 0.359 threshold) the assistant asks back.
- **The embedding models' one mistake was the same sentence:** "I found my
  glasses, thanks" -> glasses. An embedding measures what a sentence is
  about, not what the person wants. The word list's cancel rule catches it.
- **The small LLM did worst, and about 100x slower.** With the first prompt
  it answered "none" to nearly everything, including "where did I put my
  door keys" (82% "none"). Its greedy output was checked, so this is not a
  scoring error. A simpler second prompt made it answer, but wrongly: 25
  wrong on the tuning half, mostly naming an item when none was wanted. The
  tuned threshold then made it refuse almost everything again.
- A larger LLM (1.5B-3B) may reason better, but it would be 3-6x slower
  again: tens of seconds per sentence on a Pi.

## Not measured

- Real people's phrasing, and real speech-to-text output.
- Anything on a Raspberry Pi.
- LLMs above 0.5B parameters.
