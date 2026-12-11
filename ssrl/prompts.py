"""Prompts, chat rendering, and output cleaning."""
import random
import re

# Prompt of the trained models (RL and SFT) and of the start models.
SYSTEM_PROMPT = "Simplify the following sentence. Output ONLY the simplified text. Do not explain your answer."

# Instruction adapted from the ASSET annotation guidelines (prompted baselines, 0-shot and 5-shot).
ASSET_INSTRUCTION = (
    "Rewrite the following complex sentence in order to make it easier to understand by non-native speakers of "
    "English. You can do so by replacing complex words with simpler synonyms (i.e. paraphrasing), deleting "
    "unimportant information (i.e. compression), and/or splitting a long complex sentence into several simpler "
    "ones. The final simplified sentence needs to be grammatical, fluent, and retain the main ideas of its "
    "original counterpart without altering its meaning. Output ONLY the simplified text."
)
PROMPTS = ("train", "asset0", "asset5")

# The Llama 3.2 chat template writes the current date into the prompt; it is fixed at generation time.
LLAMA_DATE = "29 Jul 2026"


def few_shot_examples(valid_src, valid_refs, k=5, seed=0):
    """k fixed demonstrations from the ASSET validation set (sources with 10-30 words), one random reference each."""
    rng = random.Random(seed)
    candidates = [i for i, s in enumerate(valid_src) if 10 <= len(s.split()) <= 30]
    idx = rng.sample(candidates, k)
    return [(valid_src[i], valid_refs[rng.randrange(len(valid_refs))][i]) for i in idx]


def build_messages(prompt, sentence, shots=None):
    if prompt == "train":
        return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": sentence}]
    messages = [{"role": "system", "content": ASSET_INSTRUCTION}]
    if prompt == "asset5":
        for src, ref in shots:
            messages += [{"role": "user", "content": src}, {"role": "assistant", "content": ref}]
    messages.append({"role": "user", "content": sentence})
    return messages


def render(tokenizer, messages, llama_date=None):
    """Chat template as text, ending with the assistant header. Training uses the default date of the Llama
    template; generation fixes it with llama_date=LLAMA_DATE."""
    kwargs = {"date_string": llama_date} if llama_date else {}
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)


def clean_output(text):
    """Cleaning used inside the MeaningBERT reward: drops common preambles and quotes and keeps the first line."""
    cleaned = text
    for p in [r"^Sure, here is (the )?simplified sentence:?\s*", r"^Here is the simplification:?\s*",
              r"^The simplified text is:?\s*", r"^Simplify:?\s*"]:
        cleaned = re.sub(p, "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.strip().strip('"').strip("'")
    if "\n" in cleaned:
        cleaned = cleaned.split("\n")[0]
    return cleaned.strip()


_PREAMBLE_LINE = re.compile(
    r"^(sure|certainly|of course|okay|ok|here('s| is| are)|the simplified|simplified|simpler|a simpler|"
    r"simple version|rewritten|revised|output|answer)\b[^\n]*:\s*$|^[^\n]{0,60}:\s*$", re.IGNORECASE)
_INLINE_LABEL = re.compile(
    r"^(simplified( sentence| version| text)?|simpler( version| sentence)?|rewritten( sentence)?|output|answer)"
    r"\s*:\s*", re.IGNORECASE)


def clean_generation(text):
    """Cleaning of the evaluated outputs: clean_output extended to the chat preambles and markdown of other model
    families. As in clean_output, only the first remaining line is kept."""
    t = re.sub(r"\*\*|__|`", "", text).strip()
    lines = [line.strip() for line in t.split("\n") if line.strip()]
    while len(lines) > 1 and _PREAMBLE_LINE.match(lines[0]):
        lines.pop(0)
    first = _INLINE_LABEL.sub("", lines[0] if lines else "")
    return clean_output(first)
