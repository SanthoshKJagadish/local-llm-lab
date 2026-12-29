# local-llm-lab

Experiments from my home AI lab: a Mac Studio running open-source models locally with [Ollama](https://ollama.com). Each experiment is written up on my blog, **[Lab to Platform](https://santhoshkjagadish.github.io/blog/)**, with what I measured and what it means for building AI at enterprise scale.

## Experiments

| # | Experiment | What it shows | Post |
|---|---|---|---|
| 01 | [Hallucination vs grounding](experiments/01-hallucination-vs-grounding) | The same model invents a product from memory, then answers correctly (and 4× faster) when given the facts | [Read](https://santhoshkjagadish.github.io/blog/my-local-llm-made-things-up/) |

## Setup

You need a Mac (or Linux machine) with Python 3.9+ and Ollama. The scripts use only Python's standard library.

```bash
brew install ollama            # the engine that runs models locally
brew services start ollama     # starts it in the background on localhost:11434
ollama pull llama3.2           # downloads the model (about 2 GB)
```

## Run an experiment

```bash
cd experiments/01-hallucination-vs-grounding
python3 run.py
```

The script prints each prompt, the model's full answer and its speed numbers, then runs simple automatic checks. Your answers will differ from the post: models choose words with some randomness, so the wording changes between runs. The pattern is what to look for.

## How the code is organized

```
experiments/
  01-hallucination-vs-grounding/
    run.py      # asks the questions, prints answers and speed numbers
    checks.py   # rule-based checks: did it admit unknowns, which facts did it use
```

Each experiment folder stands alone, so you can read one without the others.
