"""Creates the administrator account (run once). The password is typed hidden."""
import sys
from getpass import getpass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.database.db import create_user, init_db

init_db()
username = input("Admin username: ").strip()
password = getpass("Admin password (min 8 characters): ")
if password != getpass("Repeat password: "):
    sys.exit("Passwords do not match.")
try:
    create_user(username, password, role="admin")
    print("Admin account created.")
except ValueError as error:
    sys.exit(str(error))
