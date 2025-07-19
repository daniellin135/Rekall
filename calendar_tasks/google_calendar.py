from datetime import timedelta, date
import datetime
import os.path
from datetime import timezone
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
import pytz
import hashlib

# IF MODIFYING THESE SCOPES, DELETE THE TOKEN.JSON FILE
SCOPES = ['https://www.googleapis.com/auth/calendar.events']

def get_calendar_service():
    creds = None
    if os.path.exists('token.json'):
        creds = Credentials.from_authorized_user_file('token.json', SCOPES)
    # If there are no (valid) credentials, let the user log in.
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                'credentials.json', SCOPES)
            creds = flow.run_local_server(port=0)
        with open('token.json','w') as f:
            f.write(creds.to_json())
    return build('calendar','v3',credentials=creds)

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
        calendarId='primary',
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
    tz = 'America/Toronto'

    # 1) FULL-DAY EVENT if no times provided
    if start_time is None and end_time is None:
        # pick a date (here: today); you could also accept a date param
        day = date.today()
        event_body = {
            'start': {'date': day.isoformat(),'timeZone':tz},
            'end':   {'date': (day+timedelta(days=1)).isoformat(),'timeZone':tz},
        }
    else:
        # normalize to timezone-aware datetimes as before…
        tzobj = pytz.timezone(tz)
        if start_time.tzinfo is None:
            start_time = tzobj.localize(start_time)
        else:
            start_time = start_time.astimezone(tzobj)

        if end_time.tzinfo is None:
            end_time = tzobj.localize(end_time)
        else:
            end_time = end_time.astimezone(tzobj)

        event_body = {
            'start':    {'dateTime': start_time.isoformat(), 'timeZone': tz},
            'end':      {'dateTime': end_time.isoformat(),   'timeZone': tz},
        }

    # common fields
    event_body.update({
        'summary': summary,
        'description': description,
        'id': _make_event_id(summary, start_time or date.today())
    })

    try:
        event = service.events().insert(
            calendarId='primary',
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
          event = service.events().insert(
              calendarId='primary',
              body=event_body
          ).execute()
          print(f"Event re-created: {event.get('htmlLink')}")
          return event
        else:
            raise