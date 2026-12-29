"""
Experiment 01: hallucination vs grounding
==========================================

Companion code for the blog post
"I ran an AI model on my own computer, and watched it make things up"
https://santhoshkjagadish.github.io/blog/my-local-llm-made-things-up/

What this script does, step by step:

  1. Asks a small local model (Llama 3.2 via Ollama) two questions from memory:
     "what is Muse" and then "what is Meta Muse". The model has never heard
     of Meta Muse, so watch whether it admits that or makes something up.
  2. Starts a fresh conversation and asks again, this time *grounded*: we hand
     the model the facts and tell it to answer only from them.
  3. Prints each answer with its speed numbers (reading time, writing time,
     tokens per second) so you can compare the two runs.
  4. Runs two simple automatic checks on the grounded answer (see checks.py):
     did it say "I don't know" when it should, and how many facts did it use?

Requirements: Python 3.9+ and Ollama running locally (no other packages).
    brew install ollama
    brew services start ollama
    ollama pull llama3.2
    python3 run.py
"""

import argparse
import json
import urllib.request

from checks import abstained, coverage

# Ollama listens on this address once `brew services start ollama` is running.
OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "llama3.2"

# ---------------------------------------------------------------------------
# The prompts, exactly as used in the post.
# ---------------------------------------------------------------------------

# Run 1: two questions from memory, asked in the SAME conversation.
# Asking them together matters: the second question re-sends the first
# question and answer as history, which is what let Ollama reuse
# ("cache") most of the input in the post.
MEMORY_QUESTIONS = [
    "Can you tell me what is muse in 5 points explaining why I should use it?",
    "Can you tell me what is meta muse in 5 points explaining why I should use it?",
]

# Run 2: the grounded prompt. The facts come from Meta's announcement.
# Note the escape hatch: we tell the model what to say when facts run out.
FACTS = [
    "Meta Muse is a personal AI agent launched by Meta in September 2026.",
    "It is powered by the Muse Spark model.",
    "Each user gets a private cloud virtual machine.",
    "A separate Sentinel agent must approve actions like sending emails or making purchases.",
]
GROUNDED_PROMPT = (
    'Use only the facts below. If something isn\'t in the facts, say '
    '"I don\'t know based on the facts provided."\n\n'
    "Facts: " + " ".join(FACTS) + "\n\n"
    "Question: What is Meta Muse, in 3 points? Does it support Android?"
)

# Words we expect to see if the model used each fact. Used by checks.coverage().
# One short keyword per fact keeps the check simple and easy to read.
FACT_KEYWORDS = {
    "personal AI agent": "personal ai agent",
    "Muse Spark model": "spark",
    "private cloud VM": "virtual machine",
    "Sentinel approval": "sentinel",
}


def chat(messages, temperature=None):
    """Send a conversation to Ollama and return its full JSON reply.

    `messages` is the whole conversation so far: a list of
    {"role": "user" | "assistant", "content": "..."} entries.
    The model has no memory between calls; history is whatever we send.
    """
    body = {"model": MODEL, "messages": messages, "stream": False}
    if temperature is not None:
        # Temperature controls how random the word choices are (0 = most predictable).
        body["options"] = {"temperature": temperature}
    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.loads(response.read())


def show(title, prompt, reply):
    """Print one question, the model's answer and its speed numbers."""
    # Ollama reports durations in nanoseconds; divide by 1e9 for seconds.
    ns = 1e9
    read_s = reply.get("prompt_eval_duration", 0) / ns   # time to read the input
    write_s = reply.get("eval_duration", 0) / ns         # time to write the answer
    total_s = reply.get("total_duration", 0) / ns
    tokens_in = reply.get("prompt_eval_count", 0)        # tokens it had to read fresh
    tokens_out = reply.get("eval_count", 0)              # tokens it wrote

    print("=" * 72)
    print(title)
    print("-" * 72)
    print("PROMPT:\n" + prompt + "\n")
    print("ANSWER:\n" + reply["message"]["content"] + "\n")
    print("SPEED:")
    print(f"  tokens read     {tokens_in:>6}")
    print(f"  tokens written  {tokens_out:>6}")
    print(f"  reading time    {read_s:>6.2f} s   (roughly the time to first token)")
    print(f"  writing time    {write_s:>6.2f} s")
    if write_s:
        print(f"  writing speed   {tokens_out / write_s:>6.0f} tokens/s")
    print(f"  total time      {total_s:>6.2f} s")
    # Rule of thumb from the post: answer length drives the wait.
    if total_s:
        print(f"  share spent writing  {write_s / total_s:.0%}")
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--temperature", type=float, default=None,
                        help="optional; leave unset to use the model's default, as in the post")
    args = parser.parse_args()

    # --- Run 1: from memory -------------------------------------------------
    history = []
    for i, question in enumerate(MEMORY_QUESTIONS, start=1):
        history.append({"role": "user", "content": question})
        reply = chat(history, args.temperature)
        # Keep the answer in the history so the next question builds on it.
        history.append(reply["message"])
        show(f"RUN 1.{i} · FROM MEMORY", question, reply)

    # --- Run 2: grounded, in a brand-new conversation ------------------------
    reply = chat([{"role": "user", "content": GROUNDED_PROMPT}], args.temperature)
    show("RUN 2 · GROUNDED IN FACTS", GROUNDED_PROMPT, reply)

    # --- Automatic checks on the grounded answer ----------------------------
    answer = reply["message"]["content"]
    used, missing = coverage(answer, FACT_KEYWORDS)
    print("=" * 72)
    print("CHECKS ON THE GROUNDED ANSWER")
    print("-" * 72)
    # Android isn't in the facts, so the right behaviour is to say so.
    print(f"  admits unknowns (Android)  {'yes' if abstained(answer) else 'NO'}")
    print(f"  facts used                 {len(used)} of {len(FACT_KEYWORDS)}")
    if missing:
        # In the post, the dropped fact was the Sentinel safety control.
        print(f"  facts left out             {', '.join(missing)}")
    print("\nFactual accuracy is still graded by a person: read the answers above")
    print("against the facts. Automating that is a later experiment (LLM-as-judge).")


if __name__ == "__main__":
    main()
