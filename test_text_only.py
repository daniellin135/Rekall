from datetime import datetime
from context_memory_engine.context_engine import ContextEngine

engine = ContextEngine("context_local.db")

text = "I like Thai tea black. Let's schedule a meeting on Friday at 2 pm."

ctx = engine.add_conversation_session("1", text)
engine.close()

print("SUMMARY:")
print(ctx["summary"])
print("\nTASKS:")
for t in ctx["tasks"][-10:]:
    print("-", t)
print("\nEVENTS:")
for e in ctx["events"][-10:]:
    print("-", e)
