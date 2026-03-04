# add_to_calendar/google_calendar.py
from __future__ import annotations

import os
import hashlib
from datetime import datetime, timedelta
from typing import Any, Dict, Optional

from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

SCOPES = ["https://www.googleapis.com/auth/calendar.events"]

DEFAULT_CALENDAR_ID = os.getenv("GOOGLE_CALENDAR_ID", "primary")  # primary = thiendan's main calendar


def _load_creds(token_path: str, client_secret_path: str) -> Credentials:
    creds: Optional[Credentials] = None

    if os.path.exists(token_path):
        creds = Credentials.from_authorized_user_file(token_path, SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            # First-time auth: opens browser, you sign into thiendan.balsdon18@gmail.com
            flow = InstalledAppFlow.from_client_secrets_file(client_secret_path, SCOPES)
            creds = flow.run_local_server(port=0)

        with open(token_path, "w", encoding="utf-8") as f:
            f.write(creds.to_json())

    return creds


def _parse_iso(dt_str: str) -> datetime:
    # dt_str from your extractor is like: 2026-01-16T14:00:00-05:00
    return datetime.fromisoformat(dt_str)


def _make_event_body(text: str, when_iso: str) -> Dict[str, Any]:
    dt = _parse_iso(when_iso)

    # If you only have a start time, choose a default duration
    end = dt + timedelta(minutes=30)

    return {
        "summary": text[:120],
        "description": text,
        "start": {"dateTime": dt.isoformat()},
        "end": {"dateTime": end.isoformat()},
    }


def _make_event_id(text: str, when_iso: str) -> str:
    """
    Create a deterministic event ID from content + time.
    Prevents duplicate inserts.

    Google requires:
    - lowercase letters
    - digits
    - max length 1024
    """
    base = f"{text.strip().lower()}_{when_iso}"
    digest = hashlib.sha1(base.encode("utf-8")).hexdigest()
    return digest[:32]

def create_event(
    text: str,
    when_iso: str,
    client_secret_path: str = "credentials.json",
    token_path: str = "token.json",
    calendar_id: str = DEFAULT_CALENDAR_ID,
) -> str:
    """
    Creates one Google Calendar event. Returns the created eventId.
    """
    creds = _load_creds(token_path=token_path, client_secret_path=client_secret_path)
    service = build("calendar", "v3", credentials=creds)

    body = _make_event_body(text=text, when_iso=when_iso)
    event_id = _make_event_id(text=text, when_iso=when_iso)

    body["id"] = event_id

    try:
        created = (
            service.events()
            .insert(calendarId=calendar_id, body=body)  # events.insert is the create call
            .execute()
        )
        return created["id"]

    except HttpError as e:
        if e.resp.status == 409:
            print("[calendar] event already exists — skipping duplicate")
            return event_id
        else:
            raise