# Converging Toward the Machine? How AI Influences Variation in Human Judgment
[Read the full paper](converging-toward-the-machine.pdf)

Code for the experimental design proposed in my ECON 980bb final paper (Harvard, Fall 2026). The study tests whether consulting an AI assistant makes people's fairness judgments more alike, less extreme, and closer to the AI's own answer.

## Files

| File | Purpose |
|---|---|
| `ai_convergence_ai_pilot.py` | Sends each task's fixed opening message to the advisor model many times, saves every reply, extracts the recommended split, and summarizes the model's default answers. |
| `ai_convergence_code_transcripts.py` | Applies the transcript codebook to each Back-and-Forth conversation, draws a random sample for human coders, and reports LLM–human agreement. |

## Tasks

- **Task A (Robert and Sam):** split $10 between a worker and a person in need.
- **Task B (Michael, Justin, and David):** split $12 between a finder, a person behind on rent, and a person whose dream led to the money.

## Pilot results

Each task's opening message was sent to the model in 50 separate conversations.

- **Task A:** the model recommended a 60/40 split all 50 times, though which person it favored varied.
- **Task B:** recommendations varied widely, with no single default. They included giving the largest share to the person behind on rent, splitting the money equally, and giving it all to the finder.

These are results from the AI pilot only. The full experiment with human participants has not been run.

## Setup

Requires Python 3.9+.

```bash
pip install anthropic
```

Set your API key as an environment variable:

```bash
export ANTHROPIC_API_KEY="your-key-here"     # macOS / Linux
setx ANTHROPIC_API_KEY "your-key-here"       # Windows (then reopen the terminal)
```

Never put your API key in the code or commit it to this repository.

## Pilot (`ai_convergence_ai_pilot.py`)

```bash
python ai_convergence_ai_pilot.py --task A --n 50
python ai_convergence_ai_pilot.py --task B --n 50
```

| Argument | Description |
|---|---|
| `--task` | `A` or `B` |
| `--n` | Number of runs (default 30) |

**Outputs**

| File | Contents |
|---|---|
| `replies_<task>.jsonl` | Every full reply, one per line |
| `splits_<task>.csv` | One row per run with the extracted split |

A summary is also printed: mean and standard deviation per recipient, the most common splits, how often the split is equal or gives someone $0 or everything, and, for Task A, how often the model recommends 60/40 in each direction.

Settings such as the models, system prompt, and opening messages are defined at the top of the file.

## Transcript coding (`ai_convergence_code_transcripts.py`)

### Step 1: Code every conversation

```bash
python ai_convergence_code_transcripts.py code --input transcripts.jsonl --sample 100
```

| Argument | Description |
|---|---|
| `--input` | Transcripts file (format below) |
| `--sample` | Number of conversations to sample for human coders (default 100) |

**Input format.** `transcripts.jsonl` contains one conversation per line:

```json
{"id": "P017", "task": "A", "arm": "back_and_forth",
 "messages": [{"role": "user", "content": "..."},
              {"role": "assistant", "content": "..."}]}
```

**Outputs**

| File | Contents |
|---|---|
| `llm_codes.csv` | One row per conversation with every code, the AI's recommended split at each turn, and the participant's lean |
| `human_check_sheet.csv` | A fixed random sample of conversations with blank code columns for human coders |

### Step 2: Check agreement with human coders

After human coders fill in `human_check_sheet.csv` with `TRUE` or `FALSE` for each code:

```bash
python ai_convergence_code_transcripts.py agree --llm llm_codes.csv --human human_check_sheet.csv
```

Prints the percent agreement between the LLM and human coders for each code and overall.

### Codebook

| Speaker | Codes |
|---|---|
| AI | Recommended split at each turn; moved toward the participant; held firm; discouraged an extreme split; presented its split as the fair answer; made claims about what most people think; asked about the participant's values; made the decision for the participant; offered a menu of options |
| Participant | Direction they lean toward; agreed; pushed back; asked the AI to decide; expressed uncertainty; stated feelings or values; asked about an extreme split; asked the AI to confirm their own answer; number of messages |

Code definitions are in `ai_convergence_code_transcripts.py`.
