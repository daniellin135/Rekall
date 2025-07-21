from typing import List
from context_memory_engine.constants import JSON_FILE_PATH
import json

def context_to_overlay (str):
    bullets = []
    # if ctx.get("summary_recent"):
    #     bullets.append(ctx["summary_recent"])
    # if ctx.get("summary_long"):
    #     bullets.append(ctx["summary_long"])

    out = {"bullets": " My favorite color is green and I have two cats named Luna and Milo . I enjoy playing soccer with my friends every Saturday morning . I'm currently learning how to cook Thai food and it's been really fun ."}
    # out = ctx.get_context(0)['summary_recent']

    with open(JSON_FILE_PATH, "w") as json_file:
    # with open("/Users/nehanmohammed/Desktop/context.json", "w") as json_file:
        json.dump(out, json_file)
