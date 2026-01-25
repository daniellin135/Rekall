from context_memory_engine.context_engine import ContextEngine
from add_to_calendar.google_calendar import create_event

engine = ContextEngine("context_local.db")

text = "I like Thai tea black. Let's schedule a meeting on Friday at 2 pm."
ctx = engine.add_conversation_session("1", text)
engine.close()

print("SUMMARY:")
print(ctx["summary"])

print("\nEVENTS:")
for e in ctx["events"][-10:]:
    print("-", e)

# --- Add the newest extracted event to Google Calendar ---
if ctx["events"]:
    e = ctx["events"][-1]

    # your extractor uses key "datetime"
    event_id = create_event(text=e["text"], when_iso=e["datetime"])
    print("\n✅ Added to Google Calendar. Event ID:", event_id)
else:
    print("\n(No events extracted)")
