from typing import List
from constants import JSON_FILE_PATH

def context_to_overlay (face_id, ctx):
    ident = ctx.get("identity", {})
    title = ident.get("name") or face_id
    if ident.get("relationship"):
        title += f" – {ident['relationship']}"

    bullets: List[str] = []
    if ctx.get("summary_recent"):
        bullets.append(ctx["summary_recent"])
    if ctx.get("summary_long"):
        bullets.append(ctx["summary_long"])

    out = {"title": title, "bullets": bullets[:2]}

    with open(JSON_FILE_PATH, "w") as outfile:
        outfile.write(out)
