import datetime
import os.path
from datetime import timezone
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
import pytz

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
        # Save the credentials for the next run
        with open('token.json', 'w') as token:
            token.write(creds.to_json())
    service = build('calendar', 'v3', credentials=creds)
    return service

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

def create_calendar_event(summary, description, start_time, end_time):
    service = get_calendar_service()
    tz = pytz.timezone('America/Toronto')

    if start_time.tzinfo is None:
        start_time = tz.localize(start_time)
    else:
        start_time = start_time.astimezone(tz)

    if end_time.tzinfo is None:
        end_time = tz.localize(end_time)
    else:
        end_time = end_time.astimezone(tz)

    if is_duplicate_event(service, summary, start_time, end_time):
        print(f"Duplicate event detected: '{summary}' at {start_time}")
        return None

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
    }

    event = service.events().insert(calendarId='primary', body=event_body).execute()
    print(f"Event created: {event.get('htmlLink')}")
    return event