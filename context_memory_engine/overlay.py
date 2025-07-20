from typing import List
from context_memory_engine.constants import JSON_FILE_PATH

def context_to_overlay (ctx):
    bullets = []
    if ctx.get("summary_recent"):
        bullets.append(ctx["summary_recent"])
    if ctx.get("summary_long"):
        bullets.append(ctx["summary_long"])

    out = {"bullets": bullets[:2]}

    return out
