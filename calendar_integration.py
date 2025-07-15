import uuid
from datetime import datetime, timedelta
import parsedatetime
import re
from google_calendar import create_calendar_event

class CalendarEvent:
    def __init__(self, title, description, start_time, end_time, person_id):
        self.title = title
        self.description = description
        self.start_time = start_time
        self.end_time = end_time
        self.person_id = person_id
        self.event_id = uuid.uuid4()

    def __repr__(self):
        return f"Event({self.title} @ {self.start_time} - {self.end_time})"

# Temporary event queue
class EventQueue:
    def __init__(self):
        self.queue = []

    def add_event(self, event):
        if not self._is_duplicate_or_overlap(event):
            self.queue.append(event)
            return True
        return False

    def _is_duplicate_or_overlap(self, new_event):
        for event in self.queue:
            if event.title == new_event.title and event.start_time == new_event.start_time:
                return True
            if (event.start_time <= new_event.start_time < event.end_time) or \
               (new_event.start_time <= event.start_time < new_event.end_time):
                return True
        return False

    def confirm_and_push_events(self):
        confirmed = []
        for event in self.queue:
            print("\n--- Confirm Event ---")
            print(f"Title: {event.title}")
            print(f"Start: {event.start_time}")
            print(f"End:   {event.end_time}")
            print(f"Description: {event.description}")
            choice = input("Add this event to Google Calendar? (y/n): ").strip().lower()
            if choice == 'y':
                create_calendar_event(
                    summary=event.title,
                    description=event.description,
                    start_time=event.start_time,
                    end_time=event.end_time
                )
                confirmed.append(event)
                print("Event added.")
            else:
                print("Skipped.")
        self.queue.clear()
        return confirmed

def extract_event_from_text(text, person_id):
    print(f"Analyzing: {text}")
    keywords = ['meet', 'call', 'appointment', 'schedule']
    if not any(keyword in text.lower() for keyword in keywords):
        return None

    title = "Meeting"
    description = text
    cal = parsedatetime.Calendar(version=parsedatetime.VERSION_CONTEXT_STYLE)
    now = datetime.now()

    # Detect time range like "2 to 5 PM"
    time_range_match = re.search(
        r'(\d{1,2}(?::\d{2})?)\s*(?:am|pm)?\s*(?:to|-)\s*(\d{1,2}(?::\d{2})?\s*(am|pm))',
        text, re.IGNORECASE
    )
    if time_range_match:
        start_phrase = time_range_match.group(1)
        end_phrase = time_range_match.group(2)
        print(f"Found time range: {start_phrase} to {end_phrase}")
        start_dt, start_status = cal.parseDT(start_phrase, sourceTime=now)
        end_dt, end_status = cal.parseDT(end_phrase, sourceTime=now)
        if start_status.hasDateOrTime and end_status.hasDateOrTime:
            return CalendarEvent(title, description, start_dt, end_dt, person_id)

    # Detect duration like "2-hour" or "90-minute"
    duration_match = re.search(r'(\d+)(?:-|\s*)(hour|minute)s?', text, re.IGNORECASE)
    duration = None
    if duration_match:
        value, unit = duration_match.groups()
        value = int(value)
        duration = timedelta(hours=value) if "hour" in unit.lower() else timedelta(minutes=value)
        print(f"Found duration: {duration}")

    # Fallback to parsedatetime full parsing
    start_dt, status = cal.parseDT(text, sourceTime=now)
    if not status.hasDateOrTime:
        print("Failed to parse datetime.")
        return None

    end_dt = start_dt + (duration if duration else timedelta(hours=1))
    print(f"Parsed start: {start_dt}, end: {end_dt}")

    return CalendarEvent(title, description, start_dt, end_dt, person_id)

# Example usage
if __name__ == "__main__":
    queue = EventQueue()
    person_id = uuid.uuid4()

    conversation = [
        "Let's have a call from 2 to 5 PM next Friday.",
        "Schedule a 2-hour meeting tomorrow at 3 PM.",
        "Book a 90-minute call in 3 hours.",
        "Let's meet at 10 AM on July 5th.",
        "We should grab coffee sometime."  # no keyword
    ]

    for line in conversation:
        event = extract_event_from_text(line, person_id)
        if event:
            success = queue.add_event(event)
            print(f"Queued: {event}" if success else f"Skipped (duplicate/overlap): {event}")
        else:
            print(f"No event found in: \"{line}\"")

    print("\nConfirming Events...")
    confirmed = queue.confirm_and_push_events()