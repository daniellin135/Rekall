from __future__ import print_function
from datetime import datetime, timezone
from datetime import timedelta, date
import datetime
import os.path
from google.oauth2.credentials import Credentials
from google.oauth2 import service_account
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from dateutil.parser import isoparse
from googleapiclient.errors import HttpError
import pytz
import hashlib

SCOPES = ['https://www.googleapis.com/auth/calendar.events']
SERVICE_ACCOUNT_FILE = "/home/rekall/Desktop/capstone/capstone-demo-466802-0fd27bed3d1a.json"

# def get_calendar_service():
#     creds = None
#     if os.path.exists('token.json'):
#         creds = Credentials.from_authorized_user_file('token.json', SCOPES)

#     if not creds or not creds.valid:
#         if creds and creds.expired and creds.refresh_token:
#             creds.refresh(Request())
#         else:
#             flow = InstalledAppFlow.from_client_secrets_file(
#                 'credentials.json', SCOPES
#             )
#             creds = flow.run_local_server(port=8080, open_browser=False)

#         with open('token.json', 'w') as token:
#             token.write(creds.to_json())

#     service = build('calendar', 'v3', credentials=creds)
#     return service

def get_calendar_service():
    # creds = service_account.Credentials.from_service_account_file(
    #     SERVICE_ACCOUNT_FILE,
    #     scopes=SCOPES
    # )

    creds = service_account.Credentials.from_service_account_file(
        "/Users/nehanmohammed/Desktop/Capstone/capstone/capstone-demo-466802-0fd27bed3d1a.json",
        scopes=SCOPES
    )
    return build("calendar", "v3", credentials=creds)

def is_duplicate_event(service, summary, start_time, end_time):
    tz = pytz.timezone('America/Toronto')
    if start_time.tzinfo is None:
        start_time = tz.localize(start_time)
    else:
        start_time = start_time.astimezone(tz)

    if end_time.tzinfo is None:
        end_time = tz.localize(end_time)
    else:
        end_time = end_time.astimezone(tz)

    time_min = start_time.isoformat()
    time_max = end_time.isoformat()

    events_result = service.events().list(
        # calendarId='primary',
        calendarId="nameerahrazi@gmail.com", #TODO: FIX THIS
        timeMin=time_min,
        timeMax=time_max,
        singleEvents=True,
        orderBy='startTime'
    ).execute()
    events = events_result.get('items', [])

    for event in events:
        existing_summary = event.get('summary', '')
        existing_start = event['start'].get('dateTime', event['start'].get('date'))
        existing_end = event['end'].get('dateTime', event['end'].get('date'))

        existing_start_dt = datetime.datetime.fromisoformat(existing_start.replace('Z', '+00:00')).astimezone(tz)
        existing_end_dt = datetime.datetime.fromisoformat(existing_end.replace('Z', '+00:00')).astimezone(tz)

        if existing_summary == summary and not (existing_end_dt <= start_time or existing_start_dt >= end_time):
            return True
    return False

def _make_event_id(summary, start_time):
    key = f"{summary}|{start_time.isoformat()}"
    # must be <=1024 chars, [a-z0-9-] only
    return hashlib.md5(key.encode()).hexdigest()

def create_calendar_event(summary, description, start_time=None, end_time=None):
    service = get_calendar_service()

    # Ensure datetime objects are timezone-aware (UTC)
    if start_time.tzinfo is None:
        start_time = start_time.replace(tzinfo=timezone.utc)
    if end_time.tzinfo is None:
        end_time = end_time.replace(tzinfo=timezone.utc)

    events_result = service.events().list(
        # calendarId='primary',
        calendarId="nameerahrazi@gmail.com", #TODO: FIX THIS
        timeMin=start_time.isoformat(),
        timeMax=end_time.isoformat(),
        singleEvents=True
    ).execute()
    events = events_result.get('items', [])

    for event in events:
        event_start = event['start'].get('dateTime')
        event_end = event['end'].get('dateTime')
        if event.get('summary') == summary and event_start and event_end:
            # Parse event times to datetime objects
            event_start_dt = isoparse(event_start)
            event_end_dt = isoparse(event_end)
            if event_start_dt == start_time and event_end_dt == end_time:
                is_duplicate = True
                print("Duplicate event detected. No new event created.")
                return  # <-- This prevents further execution

    event_body = {
        'summary': summary,
        'description': description,
        'start': {
            'dateTime': start_time.isoformat(),
            'timeZone': 'America/Toronto',
        },
        'end': {
            'dateTime': end_time.isoformat(),
            'timeZone': 'America/Toronto',
        },
        'id': _make_event_id(summary, start_time or date.today())
    }

    try:
        event = service.events().insert(
            # calendarId='primary',
            calendarId="nameerahrazi@gmail.com", #TODO: FIX THIS
            body=event_body
        ).execute()

        print(f"Event created: {event.get('htmlLink')}")
        return event

    except HttpError as e:
        status = e.resp.status
        # 409 = conflict (already exists)
        # 410 = gone (was deleted but ID still reserved)
        if status == 409:
            # real duplicate?
          if is_duplicate_event(service, summary, start_time, end_time):
              print(f"Skipping duplicate: {summary} @ {start_time}")
              return None
          # else it was deleted previously → recreate with a fresh ID
          print(f"Recreating deleted event: {summary} @ {start_time}")
          event_body.pop('id', None)
          recreated = service.events().insert(
            # calendarId='primary',
            calendarId="nameerahrazi@gmail.com", #TODO: FIX THIS
              body=event_body
          ).execute()
          print(f"Event re-created: {recreated.get('htmlLink')}")
          return recreated
        else:
            raise