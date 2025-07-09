from typing import Dict, Any, List

def context_to_overlay (face_id, ctx, fallback_name):
    ident = ctx.get("identity", {})
    title = ident.get("name") or fallback_name or face_id
    if ident.get("relationship"):
        title += f" – {ident['relationship']}"

    bullets: List[str] = []
    if ctx.get("summary_recent"):
        bullets.append(ctx["summary_recent"])
    if ctx.get("summary_long"):
        bullets.append(ctx["summary_long"])

    out = {"title": title, "bullets": bullets[:2]}
    return out
