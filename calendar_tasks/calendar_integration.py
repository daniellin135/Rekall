import uuid
from datetime import datetime, timedelta
import parsedatetime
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
        self.queue.clear()
        return confirmed

def extract_event_from_text(text, person_id):
    print(f"Analyzing: {text}")

    cal = parsedatetime.Calendar(version=parsedatetime.VERSION_CONTEXT_STYLE)
    now = datetime.now()

    start_dt, status = cal.parseDT(text, sourceTime=now)
    if not status.hasDateOrTime:
        print("No datetime detected.")
        return None
    
    if not status.hasTime:
        # text had no time component, so override with your default
        start_dt = start_dt.replace(hour=9, minute=0, second=0)

    # Check if time specified (hour or minute non-zero)
    time_specified = (start_dt.hour != 0 or start_dt.minute != 0)
    if not time_specified:
        # Set default time 9:00 AM
        start_dt = start_dt.replace(hour=9, minute=0)

    end_dt = start_dt + timedelta(hours=1)

    title = "Scheduled Event"
    description = text

    return CalendarEvent(title, description, start_dt, end_dt, person_id)

# Example usage
if __name__ == "__main__":
    queue = EventQueue()
    person_id = uuid.uuid4()

    conversation = [
        "The meeting is scheduled for August 2 at 10:30am.",
        "Submit the paper by Wednesday.",
        "Report due on 09/15.",
        "Office hours: Mondays and Thursdays.",
        "Let's have a call from 2 to 5 PM next Friday.",
        "Schedule a 2-hour meeting tomorrow at 3 PM.",
        "Book a 90-minute call in 3 hours.",
        "Let's meet at 10 AM on July 5th.",
        "We should grab coffee sometime."  # no datetime here, will be skipped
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