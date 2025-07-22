from typing import List
from context_memory_engine.constants import JSON_FILE_PATH
import json

_last = ""

def context_to_overlay (str):
    # bullets = []
    # if ctx.get("summary_recent"):
    #     bullets.append(ctx["summary_recent"])
    # if ctx.get("summary_long"):
    #     bullets.append(ctx["summary_long"])

    global _last
    out = str
    if out == _last:
        return       # skip writing, it’s identical
    _last = out

    # out = ctx.get_context(0)['summary_recent']

    with open(JSON_FILE_PATH, "w") as json_file:
    # with open("/Users/nehanmohammed/Desktop/context.json", "w") as json_file:
        json.dump(out, json_file)

def clear_context_to_overlay():
    out = {"notes": ""}

    with open(JSON_FILE_PATH, "w") as json_file:
    # with open("/Users/nehanmohammed/Desktop/context.json", "w") as json_file:
        json.dump(out, json_file)