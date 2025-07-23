import uuid
from datetime import datetime, timedelta
import parsedatetime
import re
from add_to_calendar.google_calendar import create_calendar_event
import json
import time
import cv2
from pynput import keyboard as pynput_keyboard
import pytz
from multiprocessing.managers import BaseManager

# class KeyManager(BaseManager): pass 
# KeyManager.register('get_key_event')
# manager = KeyManager(address=('localhost',50000), authkey=b'abc')
# manager.connect()
# key_event = manager.get_key_event()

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
    
    # def detect_yes_or_no(self, time_threshold=10):
    #     presses = []
    #     start_time = time.time()

    #     while time.time() - start_time < time_threshold: 
    #         if key_event.is_set(): 
    #             key_event.clear()
    #             now = time.time()
    #             presses.append(now)
    #             print(f"detected 'y' presses at s")

    #         if len(presses) == 2 and (presses[1] - presses[0]) < time_threshold: 
    #             print("Double 'y' detected - ACCEPTED EVENT")
    #             return True

    #         time.sleep(0.1)

    #     if len(presses) == 1: 
    #         print("single 'y' detected - REJECTED EVENT")
    #         return False
    #     print("no 'y' presses detected - REJECTED EVENT")
    #     return False

    #     # presses = []

    #     # def on_press(key):
    #     #     try:
    #     #         # if key.char == 'y':
    #     #         if key_event.is_set():
    #     #             presses.append(time.time())
    #     #             key_event.clear()
    #     #     except AttributeError:
    #     #         pass

    #     # listener = pynput_keyboard.Listener(on_press=on_press)
    #     # listener.start()

    #     # print("Waiting for first 'y' keypress...")
    #     # start_time = time.time()

    #     # while time.time() - start_time < time_threshold:
    #     #     if len(presses) == 1:
    #     #         print("Got first 'y', waiting for possible second...")
    #     #     if len(presses) == 2 and (presses[1] - presses[0]) < time_threshold:
    #     #         listener.stop()
    #     #         print("ACCEPTED")
    #     #         return True  # double press (yy) = accept
    #     #     time.sleep(0.1)

    #     # listener.stop()
    #     # return False  # single press or timeout = reject

    def confirm_and_push_events(self):
        confirmed = []
        for event in self.queue:
            # print(f"trying to confirm event: {event}")
            # # Send out prompt for permission
            # out = {"Question": "Add this event to Google Calendar?", "Title": event.title, "Start": event.start_time.isoformat(), "End": event.end_time.isoformat(), "Description": event.description}
            # json_pi = "home/rekall/Desktop/prompt.json"
            # json_local = "/Users/nehanmohammed/Desktop/prompt.json"
            # with open(json_local, "w") as json_file:
            # # with open(json_pi, "w") as json_file:
            #     json.dump(out, json_file)

            accept_event = True # TODO: remove this when prompt is brought back                
            # accept_event = self.detect_yes_or_no(time_threshold=10)

            if accept_event:
                # send to calendar 
                create_calendar_event(
                    summary=event.title,
                    description=event.description,
                    start_time=event.start_time,
                    end_time=event.end_time
                )
                confirmed.append(event)

            # clear prompt
            # out = {"Question": "", "Title": "", "Start": "", "End": "", "Description": ""}
            # json_pi = "home/rekall/Desktop/prompt.json"
            # json_local = "/Users/nehanmohammed/Desktop/prompt.json"
            # with open(json_local, "w") as json_file:
            # # with open(json_pi, "w") as json_file:
            #     json.dump(out, json_file)

        self.queue.clear()
        return confirmed

def extract_event_from_text(text, person_id):
    print(f"Analyzing: {text}")
    keywords = ['meet', 'call', 'appointment', 'schedule', 'exam', 'class', 'lecture', 'final', 'event']
    if not any(keyword in text.lower() for keyword in keywords):
        return None

    # Extract title from before " at "
    title_match = re.split(r"\bat\b", text, flags=re.IGNORECASE)
    title = title_match[0].strip() if title_match else "Event"
    description = text

    cal = parsedatetime.Calendar(version=parsedatetime.VERSION_CONTEXT_STYLE)
    now = datetime.now()
    tz = pytz.timezone("America/Toronto")

    # Extract date phrase (e.g., "on August 10, 2025")
    date_match = re.search(r'on\s+([A-Za-z]+\s+\d{1,2},\s+\d{4})', text, re.IGNORECASE)
    date_phrase = date_match.group(1) if date_match else None

    # Parse time range (e.g., "6:00pm to 8:00pm")
    time_range_match = re.search(
        r'(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)\s*(?:to|-)\s*(\d{1,2}(?::\d{2})?\s*(?:am|pm))',
        text, re.IGNORECASE
    )

    if time_range_match:
        start_time_phrase = time_range_match.group(1)
        end_time_phrase = time_range_match.group(2)

        full_start = f"{start_time_phrase} on {date_phrase}" if date_phrase else start_time_phrase
        full_end = f"{end_time_phrase} on {date_phrase}" if date_phrase else end_time_phrase

        start_dt, start_status = cal.parseDT(full_start, sourceTime=now)
        end_dt, end_status = cal.parseDT(full_end, sourceTime=now)

        if start_status.hasDateOrTime and end_status.hasDateOrTime:
            # Ensure timezone is set
            if start_dt.tzinfo is None:
                start_dt = tz.localize(start_dt)
            else:
                start_dt = start_dt.astimezone(tz)

            if end_dt.tzinfo is None:
                end_dt = tz.localize(end_dt)
            else:
                end_dt = end_dt.astimezone(tz)

            print(f"Parsed start: {start_dt}, end: {end_dt}")
            return CalendarEvent(title, description, start_dt, end_dt, person_id)

    # Detect fixed duration
    duration_match = re.search(r'(\d+)(?:-|\s*)(hour|minute)s?', text, re.IGNORECASE)
    duration = None
    if duration_match:
        duration = timedelta(hours=value) if "hour" in unit.lower() else timedelta(minutes=value)
        print(f"Found duration: {duration}")

    # Fallback: full parsing of whole text
    start_dt, status = cal.parseDT(text, sourceTime=now)
    if not status.hasDateOrTime:
        print("Failed to parse datetime.")
        return None

    end_dt = start_dt + (duration if duration else timedelta(hours=1))

    # Localize fallback times
    if start_dt.tzinfo is None:
        start_dt = tz.localize(start_dt)
    else:
        start_dt = start_dt.astimezone(tz)

    if end_dt.tzinfo is None:
        end_dt = tz.localize(end_dt)
    else:
        end_dt = end_dt.astimezone(tz)

    print(f"Parsed fallback start: {start_dt}, end: {end_dt}")
    return CalendarEvent(title, description, start_dt, end_dt, person_id)


def add_calendar_event(conversation, face_id):
    queue = EventQueue()

    for line in conversation:
        event = extract_event_from_text(line, face_id)
        if event:
            success = queue.add_event(event)
            print(f"Queued: {event}" if success else f"Skipped (duplicate/overlap): {event}")
        else:
            print(f"No event found in: \"{line}\"")
    
    queue.confirm_and_push_events()
