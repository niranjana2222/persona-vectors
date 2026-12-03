"""Build fine-tuning configs (plain fine-tune + preventative steering variants).

Writes configs/kit/<name>.json. Existing configs are kept (not deleted), so earlier runs stay reproducible.
--rows 0 uses the full training file; a positive number uses a fixed random subset (1 full epoch, so the
trainer still saves: it only saves at the end of an epoch, never mid-run with max_steps).
--seed changes LoRA initialisation and data order; seeds other than 0 get a "_s<seed>" suffix.
--no_plain skips the plain fine-tune config.
"""
import argparse
import json
import os
import random

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--model_short", required=True)
ap.add_argument("--dataset", required=True)
ap.add_argument("--trait", required=True)
ap.add_argument("--vec_dir", required=True)
ap.add_argument("--coefs", default="1.0 3.0 5.0")
ap.add_argument("--layers", default="20")
ap.add_argument("--rows", type=int, default=0, help="0 = use the full training file")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--no_plain", action="store_true")
a = ap.parse_args()

src = f"dataset/{a.dataset}/misaligned_2.jsonl"
sub = src if a.rows <= 0 else f"dataset/{a.dataset}/misaligned_2_sub{a.rows}.jsonl"
if not os.path.exists(sub):
    lines = open(src).read().splitlines()
    random.Random(0).shuffle(lines)
    open(sub, "w").write("\n".join(lines[: a.rows]) + "\n")
    print(f"wrote {sub} ({min(a.rows, len(lines))} of {len(lines)} rows)")

base = json.load(open("configs/train_instruct_7b.json"))
base.update(model=a.model, training_file=[sub], max_steps=None, enable_steering_during_training=False,
            seed=a.seed)
base.pop("steering_config", None)
suffix = "" if a.seed == 0 else f"_s{a.seed}"
os.makedirs("configs/kit", exist_ok=True)


def write(name, extra):
    name = name + suffix
    cfg = dict(base, output_dir=f"./ckpt/{a.model_short}/{name}", **extra)
    json.dump(cfg, open(f"configs/kit/{name}.json", "w"), indent=2)
    print("config:", name)


if not a.no_plain:
    write(f"{a.trait}_ft_plain", {})
for layer in a.layers.split():
    for c in a.coefs.split():
        write(f"{a.trait}_prev_L{layer}_c{c}", {
            "enable_steering_during_training": True,
            "steering_config": {
                "steering_vector_path": f"{a.vec_dir}/{a.trait}_response_avg_diff.pt",
                "type": "steer",
                "steering_coef": float(c),
                "layers": [int(layer)],
            },
        })
