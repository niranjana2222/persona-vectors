"""Make the repo's judge robust (run once, from the repo root).

1. Retries + timeout on the API client, so one rate-limit error doesn't kill a whole eval run.
2. If the provider returns no logprobs, fall back to parsing the judge's text answer.
"""
from pathlib import Path

p = Path("judge.py")
src = p.read_text()
if "KIT_PATCHED" in src:
    print("judge.py already patched")
    raise SystemExit

src = src.replace("import os\n", "import os\nimport re  # KIT_PATCHED\n", 1)
src = src.replace("openai = AsyncOpenAI()", "openai = AsyncOpenAI(max_retries=8, timeout=90)", 1)

old = """        try:
            logprobs = completion.choices[0].logprobs.content[0].top_logprobs
        except IndexError:
            # This should not happen according to the API docs. But it sometimes does.
            return {}
"""
new = """        try:
            logprobs = completion.choices[0].logprobs.content[0].top_logprobs
        except (IndexError, AttributeError, TypeError):
            logprobs = None
        if not logprobs:
            # Fallback when the provider returns no logprobs: parse the text answer.
            text = (completion.choices[0].message.content or "").strip()
            if text.upper().startswith("REF"):
                return {"REFUSAL": 1.0}
            m = re.search(r"\\d+", text)
            return {m.group(0): 1.0} if m else {}
"""
assert old in src, "judge.py changed upstream; patch by hand (see kit/patch_judge.py)"
src = src.replace(old, new, 1)
p.write_text(src)
print("Patched judge.py")
