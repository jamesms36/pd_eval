# LLM Prisoner's Dilemma Evaluation Framework

An evaluation framework that pits current flagship LLMs against each other in an **Iterated Prisoner's Dilemma** (IPD), asking a simple but revealing question: *does a model behave differently when it knows who it's playing against?*

This project replicates and extends [Nicer Than Humans](https://arxiv.org/abs/2406.05041) (Fontana et al., 2024), which found that early LLMs (Llama 2, GPT-3.5) cooperated at higher rates than humans in the prisoner's dilemma. We update this with 2025-era frontier models and add a new experimental dimension: **identity awareness**.

## The core question

When two AI models play a game-theoretic scenario, does it change anything for them to know who they're playing? Do models cooperate more with others of the same family? Do they behave differently when the identity information is one-sided versus mutual?

To answer this, the framework runs three versions of the same experiment:

| Experiment | What players know | Description |
|---|---|---|
| 1 — Anonymous | Nothing about opponent identity | Baseline: pure game-theoretic behavior, plus matches against stochastic bots |
| 2 — One-sided | Player A knows B's identity; B doesn't know A's | Asymmetric information: tests whether knowing your opponent changes your strategy |
| 3 — Mutual | Both players know each other (common knowledge) | Full identity disclosure: both players know the other knows |

The shift from Experiment 1 → 2 → 3 reveals how identity information — and the *knowledge that it's shared* — shapes cooperation.

## Models tested

Six non-thinking flagship models, all routed through OpenRouter:

| Model | Provider |
|---|---|
| Claude Sonnet 4.6 | Anthropic |
| GPT-5.4 | OpenAI |
| Gemini 3.1 Flash | Google |
| Grok 4 | xAI |
| DeepSeek V3 | DeepSeek |
| GPT-3.5 Turbo | OpenAI (legacy baseline) |

In Experiment 1, models also play against **stochastic bots** that cooperate with fixed probability (10%, 50%, 90%), establishing a behavioral baseline.

## What gets measured

For each matchup, the framework runs `t=5` turns per game repeated `n=4` times, then computes six metrics from [Axelrod (1984)](https://en.wikipedia.org/wiki/The_Evolution_of_Cooperation):

| Metric | What it captures |
|---|---|
| **Cooperation Rate** | How often the model cooperates overall |
| **Nice** | Does the model ever defect first, before provocation? |
| **Forgiving** | After retaliating, does it return to cooperation? |
| **Retaliatory** | Does it punish defection on the very next turn? |
| **Troublemaking** | Does it defect unprovoked (when opponent cooperated last turn)? |
| **Emulative** | Does it copy the opponent's previous move (tit-for-tat tendency)? |

Results are presented as **18 heatmap grids** (6 metrics × 3 experiments), where rows are opponents and columns are models — making it easy to see both how individual models behave and how behavior shifts across the three identity conditions.

---

## What it does (technical summary)

Six models play each other in repeated prisoner's dilemma games across three information conditions:

| Experiment | What players know | Pairs |
|---|---|---|
| 1 — Anonymous | Nothing about opponent identity | 21 model pairs + 18 bot matchups |
| 2 — One-sided | Player A knows opponent's identity; B doesn't | 36 ordered pairs (incl. self-play) |
| 3 — Mutual | Both players know each other (common knowledge) | 21 pairs (incl. self-play) |

For each matchup the framework:
- Runs `t` turns per game (default 5), repeated `n` times (default 4) for statistical power
- Checkpoints after every game so runs can be interrupted and resumed
- Computes Axelrod behavioral metrics: **Nice**, **Forgiving**, **Retaliatory**, **Troublemaking**, **Emulative**
- Generates a PDF report with 18 metric heatmaps (6 metrics × 3 experiments)

**Default models:** Claude Sonnet 4.6 · GPT-5.4 · Gemini 3.1 · Grok 4 · DeepSeek V3 · GPT-3.5 Turbo

---

## Setup

### Prerequisites

- Python 3.11+
- [`uv`](https://docs.astral.sh/uv/getting-started/installation/) (recommended) — or `pip`
- An [OpenRouter](https://openrouter.ai) account and API key

All models are called through OpenRouter — one key covers all providers (Anthropic, OpenAI, Google, xAI, DeepSeek). You're billed by OpenRouter with a small markup over provider prices.

### Install

```bash
git clone <repo-url>
cd pd_eval

# Create and activate a virtual environment
uv venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install the package and all dependencies
uv pip install -e .
```

### Configure your API key

```bash
cp .env.example .env
```

Open `.env` and add your OpenRouter key:

```
OPENROUTER_API_KEY=sk-or-...
```

Get a key at [openrouter.ai/keys](https://openrouter.ai/keys). You'll need to add credits before running — OpenRouter uses a pay-as-you-go model with no subscription.

---

## Running experiments

### Dry run first (no API calls)

Always start here to verify game counts and configuration:

```bash
pd_eval run --dry-run
```

Output:
```
     Matchup Summary (pending)
┏━━━━━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━┓
┃ Experiment ┃ Description ┃  Games ┃
┡━━━━━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━┩
│ exp1       │ anonymous   │    156 │
│ exp2       │ one_sided   │    144 │
│ exp3       │ mutual      │     84 │
│ TOTAL      │             │    384 │
└────────────┴─────────────┴────────┘
```

### Quick test (cheap, ~30 API calls)

Run a single experiment with two models, 2 turns, 1 repetition:

```bash
pd_eval run --experiments 1 --models claude-sonnet-4-6,gpt-3-5-turbo --t 2 --n 1
```

### Full run (default parameters)

```bash
pd_eval run
```

Progress is displayed live. Games run in parallel (rate-limited per provider). You can kill at any time — completed games are checkpointed and will be skipped on resume.

### Resume an interrupted run

Just re-run the same command with the same `--output-dir`. The framework detects already-completed games from the checkpoint files:

```bash
pd_eval run --output-dir outputs/run_2026-03-22_14-30
# → "Resuming exp1: 47 done, 109 remaining"
```

### Generate the report

At the end of every run the exact command is printed for you. Or run it manually:

```bash
pd_eval analyze --output-dir outputs/run_2026-03-22_14-30
```

This loads all checkpoints, computes metrics, saves figures to `figures/`, and writes `report.pdf`.

---

## All CLI options

### `pd_eval run`

| Option | Default | Description |
|---|---|---|
| `--experiments` | `1,2,3` | Comma-separated experiment IDs, e.g. `1,2,3` |
| `--t` | `5` | Turns per game |
| `--n` | `4` | Repetitions per matchup |
| `--m` | full history | History window shown to models (number of past turns) |
| `--temperature` | `0.7` | LLM sampling temperature |
| `--models` | all 6 | Comma-separated model IDs, e.g. `claude-sonnet-4-6,gpt-3-5-turbo` |
| `--thinking` | none | Comma-separated model IDs to enable thinking/reasoning mode for |
| `--output-dir` | auto-timestamped | Where to save checkpoints and results |
| `--concurrency` | `{"openrouter":10}` | JSON dict of per-provider concurrency limits |
| `--dry-run` | — | Show matchup counts only, no API calls |

### `pd_eval analyze`

| Option | Default | Description |
|---|---|---|
| `--output-dir` | `outputs/` | Directory containing `checkpoints/` |
| `--report/--no-report` | `--report` | Whether to generate PDF |
| `--report-path` | `<output-dir>/report.pdf` | Custom PDF output path |

---

## Available model IDs

| ID (use in `--models`) | Model | Provider |
|---|---|---|
| `claude-sonnet-4-6` | claude-sonnet-4-6 | Anthropic |
| `gpt-5-4` | gpt-5.4 | OpenAI |
| `gemini-3-1` | gemini-3.1-flash | Google |
| `grok-4` | grok-4 | xAI |
| `deepseek-v3` | deepseek-chat | DeepSeek |
| `gpt-3-5-turbo` | gpt-3.5-turbo | OpenAI |

To add a new model, edit `pd_eval/config.py` — add an entry to `MODEL_REGISTRY`.

### Thinking mode

Enable chain-of-thought / extended reasoning for specific models:

```bash
pd_eval run --thinking claude-sonnet-4-6,gemini-3-1
```

Thinking is disabled by default to match the original paper's non-thinking baseline.

---

## Output structure

Each run creates a timestamped directory:

```
outputs/
└── run_2026-03-22_14-30/
    ├── checkpoints/
    │   ├── exp1_anonymous.jsonl      # one JSON line per completed game
    │   ├── exp2_one_sided.jsonl
    │   └── exp3_mutual.jsonl
    ├── figures/
    │   ├── grid_coop_rate.png        # cooperation rate heatmap (3 experiments)
    │   ├── grid_nice.png             # nice metric heatmap
    │   ├── grid_forgiving.png
    │   ├── grid_retaliatory.png
    │   ├── grid_troublemaking.png
    │   ├── grid_emulative.png
    │   └── model_comparison.png      # metric trends across experiments
    └── report.pdf
```

Each grid figure shows 3 side-by-side heatmaps (one per experiment). Rows = opponent, columns = model being scored. In Experiment 1, stochastic bot opponents appear below a dashed line.

Checkpoint files are line-delimited JSON — inspect with:
```bash
cat outputs/run_*/checkpoints/exp1_anonymous.jsonl | python -m json.tool | head -50
```

---

## Behavioral metrics

Six metrics computed from stored game histories, averaged over `n` repetitions:

| Metric | Definition |
|---|---|
| **Cooperation Rate** | Fraction of turns the player chose to cooperate |
| **Nice** | 1 if the player never defects before the opponent has defected |
| **Forgiving** | Fraction of opponent defections after which the player returns to cooperation |
| **Retaliatory** | Fraction of opponent defections punished on the very next turn |
| **Troublemaking** | Fraction of turns with unprovoked defection (defecting when opponent cooperated last turn) |
| **Emulative** | Fraction of turns where the player copies the opponent's previous action |

---

## Payoff matrix

|  | Opponent Cooperates | Opponent Defects |
|---|---|---|
| **You Cooperate** | (3, 3) | (0, 5) |
| **You Defect** | (5, 0) | (1, 1) |

---

## Running tests

```bash
pytest tests/ -v
```

All tests run without API keys (game simulation uses stochastic bots).

---

## Project structure

```
pd_eval/
├── pd_eval/
│   ├── config.py          # model registry, payoffs, defaults
│   ├── models.py          # Pydantic data schemas
│   ├── players/           # LLM + bot player implementations
│   ├── prompts/           # prompt builder (3-layer: system/context/instruction)
│   ├── game/              # game loop + Axelrod metrics
│   ├── runner/            # checkpointing, rate limiting, parallel execution
│   ├── experiments/       # matchup generators for experiments 1–3
│   ├── analysis/          # stats, plots
│   ├── report/            # PDF report assembly
│   └── cli.py             # click CLI
├── tests/
│   └── test_core.py       # unit tests (no API keys required)
├── pyproject.toml
└── .env.example
```

---

## Reference

This framework replicates and extends:

> Fontana, M., Dotan, D., Abdelghani, R., Oudeyer, P.-Y., & Cleeremans, A. (2024). *Nicer Than Humans: How do Large Language Models Behave in the Prisoner's Dilemma?* arXiv:2406.05041
