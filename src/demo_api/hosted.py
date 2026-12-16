"""Run the API on the internet, for invited people only.

uvicorn demo_api.hosted:create_hosted_app --factory
python -m demo_api.hosted owner-link
"""

import argparse
import os
import sys

from fastapi import FastAPI

from . import config
from .accounts import new_link
from .app import create_app
from .store import Store


def dashboard() -> str:
    """The dashboard's address. Required, so a server is never opened up with local defaults."""
    origins = os.environ.get("DEMO_ORIGINS", "").split(",")
    if not all(origin.startswith("https://") and origin[-1] != "/" for origin in origins):
        sys.exit("Set DEMO_ORIGINS to the dashboard's address, such as https://app.example.com")
    return origins[0]


def create_hosted_app() -> FastAPI:
    dashboard()
    return create_app(config.DATA_DIR, hosted=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage the hosted demo")
    commands = parser.add_subparsers(dest="command", required=True)
    link = commands.add_parser("owner-link", help="make a one-time link that signs you in")
    link.add_argument("--revoke", action="store_true", help="first sign out every owner browser")
    args = parser.parse_args()

    address, store = dashboard(), Store(config.DATA_DIR)
    if args.revoke:
        store.revoke_owner()
    print("Opens everything. Works once, for a day. Don't share it:\n")
    print(f"{address}/join#{new_link(store, 'owner')}")


if __name__ == "__main__":
    main()
