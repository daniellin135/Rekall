from typing import List
from context_memory_engine.constants import JSON_FILE_PATH
import json

last = ""

def context_to_overlay (ctx):
    print(f"ctx that overlay got is {ctx}")
    out = {"notes": ctx['summary_long'],
           "notes2": ctx['summary_recent']}
    print(f"writing out to json file: {out}")
    global last
    if out == last:
        return       # skip writing, it’s identical
    last = out

    # with open(JSON_FILE_PATH, "w") as json_file:
    with open("/Users/nehanmohammed/Desktop/context.json", "w") as json_file:
        json.dump(out, json_file)

def clear_context_to_overlay():
    print("clearing")
    out = {"notes": "", 
           "notes2": ""}

    # with open(JSON_FILE_PATH, "w") as json_file:
    with open("/Users/nehanmohammed/Desktop/context.json", "w") as json_file:
        json.dump(out, json_file)