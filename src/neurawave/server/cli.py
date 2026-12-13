"""nw-server: set up and run the NeuraWave server.

    nw-server init-db                      create data/server/neurawave.db, seed rooms A and B
    nw-server create-user --username u [--role staff|admin]   prompts for the password
    nw-server create-admin --username u    same as create-user --role admin
    nw-server run [--host 127.0.0.1] [--port 8000]

Set NW_SECRET_KEY before `run` (see neurawave.server for all settings).
"""
from __future__ import annotations

import argparse
import getpass
import logging
import os
import sys

from .auth import ROLES, create_user
from .db import DEFAULT_DB_PATH, connect, init_db


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="nw-server", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("init-db", help="create the database and seed rooms (safe to re-run)")
    user = sub.add_parser("create-user", help="create a Staff or Admin account")
    user.add_argument("--username", required=True)
    user.add_argument("--role", choices=ROLES, default="staff")
    user.add_argument("--display-name", default="")
    admin = sub.add_parser("create-admin", help="create an Admin account")
    admin.add_argument("--username", required=True)
    admin.add_argument("--display-name", default="")
    run = sub.add_parser("run", help="start the dashboard and MQTT ingest")
    run.add_argument("--host", default="127.0.0.1")
    run.add_argument("--port", type=int, default=8000)
    args = p.parse_args(argv)

    db_path = os.environ.get("NW_DB_PATH", DEFAULT_DB_PATH)
    site = os.environ.get("NW_SITE", "lab")

    if args.command == "init-db":
        init_db(db_path, site)
        print(f"Database ready at {db_path} (site {site}, rooms A and B).")
        return 0

    if args.command in ("create-user", "create-admin"):
        role = "admin" if args.command == "create-admin" else args.role
        init_db(db_path, site)
        password = getpass.getpass("Password: ")
        if password != getpass.getpass("Repeat password: "):
            print("Passwords do not match.", file=sys.stderr)
            return 1
        conn = connect(db_path)
        try:
            create_user(conn, args.username, password, role, args.display_name)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        finally:
            conn.close()
        print(f"{role.capitalize()} {args.username!r} created.")
        return 0

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from . import create_app
    try:
        app = create_app()
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    # threaded: every open dashboard holds one SSE connection. No reloader, so
    # the MQTT ingest thread starts exactly once.
    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
