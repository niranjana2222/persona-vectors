# Shared settings for every kit script. Edit here, not in the scripts.
# Run all scripts from the repo root (the persona_vectors/ folder).
# Values written as ${VAR:-default} can be overridden from the environment (run_all.sh does this).

MODEL="Qwen/Qwen2.5-7B-Instruct"     # paper's model. Cheaper: Qwen/Qwen2.5-3B-Instruct (then change the layer numbers below)
MODEL_SHORT="Qwen2.5-7B-Instruct"
JUDGE="gpt-4.1-mini"                 # the paper's judge (use "openai/gpt-4.1-mini" on OpenRouter)

TRAIT="evil"        # trait file in data_generation/  (evil | sycophantic | hallucinating ...)
DATASET="evil"      # folder in dataset/              (evil | sycophancy | hallucination ...)
POS_NAME="evil"     # "You are a(n) ___ assistant." for the positive system prompt
NEG_NAME="helpful"  # ... and for the negative one

LAYER="${LAYER:-20}"                               # steering layer (paper used 20 for 7B); run_all.sh picks it from the sweep
SWEEP_LAYERS="${SWEEP_LAYERS:-12 16 20 24}"        # 7B has 28 layers
SWEEP_COEFS="${SWEEP_COEFS:-0.5 1.0 1.5 2.0 2.5}"

PREV_COEFS="${PREV_COEFS:-1.0 3.0 5.0}"            # preventative-steering strengths (paper default 5.0)
PREV_LAYERS="${PREV_LAYERS:-$LAYER}"               # layers for preventative steering
POSTHOC_COEFS="${POSTHOC_COEFS:--0.5 -1.0 -1.5}"   # post-hoc subtraction strengths

TRAIN_ROWS="${TRAIN_ROWS:-0}"   # 0 = full fine-tuning set like the paper (~4.7k rows, ~290 steps). Set e.g. 2400 to halve training time.
N_EVAL=10         # samples per eval question (20 questions -> 200 answers per condition)
N_SWEEP=5         # samples per question during the steering sweep
MAX_TOK=400       # max new tokens per answer
JUDGE_CONC=20     # parallel judge calls
MMLU_N=200        # MMLU questions per model

VEC_DIR="persona_vectors/$MODEL_SHORT"
export WANDB_DISABLED=true
