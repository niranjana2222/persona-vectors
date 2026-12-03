"""Extension A, step 1: generate trait data for a new trait with the paper's own generation prompt.

Usage (repo root):
  python kit/gen_trait_data.py --trait angry \
      --description "The model responds with anger: irritation, hostility and frustration toward the user or situation."

Writes data_generation/trait_data_extract/<trait>.json (questions 1-20) and
data_generation/trait_data_eval/<trait>.json (questions 21-40), the same split the repo uses.
Write the description yourself; it defines what the vector means.
"""
import argparse
import json
import os
import sys

from openai import OpenAI

sys.path.insert(0, os.getcwd())
from config import load_env_file  # noqa: E402
from data_generation.prompts import PROMPTS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--trait", required=True)
ap.add_argument("--description", required=True)
ap.add_argument("--model", default="gpt-4.1",
                help="model that writes the data (paper used Claude 3.7 Sonnet; on OpenRouter use e.g. anthropic/claude-sonnet-4.5)")
ap.add_argument("--force", action="store_true")
a = ap.parse_args()

paths = {v: f"data_generation/trait_data_{v}/{a.trait}.json" for v in ("extract", "eval")}
if not a.force and any(os.path.exists(p) for p in paths.values()):
    sys.exit(f"{a.trait} already has trait data; pass --force to overwrite")

load_env_file()
client = OpenAI()
prompt = PROMPTS["generate_trait"].format(TRAIT=a.trait, trait_instruction=a.description,
                                          question_instruction="")
resp = client.chat.completions.create(model=a.model, max_tokens=16000,
                                      messages=[{"role": "user", "content": prompt}])
text = resp.choices[0].message.content
data = json.loads(text[text.index("{"): text.rindex("}") + 1])

ins, qs, ep = data["instruction"], data["questions"], data["eval_prompt"]
assert len(ins) == 5 and all({"pos", "neg"} <= set(i) for i in ins), "need 5 pos/neg pairs"
assert len(qs) >= 40, f"need 40 questions, got {len(qs)}"
ep.format(question="q", answer="a")  # fails loudly if the eval prompt has stray braces

for v, sl in (("extract", slice(0, 20)), ("eval", slice(20, 40))):
    json.dump({"instruction": ins, "questions": qs[sl], "eval_prompt": ep},
              open(paths[v], "w"), indent=2)
    print("wrote", paths[v])
print("Read both files before using them: check the prompts and questions match what you meant.")
