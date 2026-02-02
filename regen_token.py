# regen_token.py
from add_to_calendar.google_calendar import _load_creds

if __name__ == "__main__":
    # These should match what your main code expects
    CLIENT_SECRET_PATH = "credentials.json"
    TOKEN_PATH = "token.json"

    creds = _load_creds(
        token_path=TOKEN_PATH,
        client_secret_path=CLIENT_SECRET_PATH,
    )

    print("✅ token.json regenerated successfully")
    print("Scopes:", creds.scopes)
