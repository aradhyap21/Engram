"""
Engram — command-line administration (run on the server, with its .env).

    python -m backend.admin workspaces                         # list workspaces
    python -m backend.admin create-workspace "Sales"           # prints its id
    python -m backend.admin create-key WORKSPACE_ID "CI bot" --scopes read,write
    python -m backend.admin keys WORKSPACE_ID                  # list (no secrets)
    python -m backend.admin revoke-key WORKSPACE_ID KEY_ID
    python -m backend.admin set-member WORKSPACE_ID ada@example.com owner

A new key is printed once; store it then. Changes are recorded in the audit
log with the actor "admin-cli". "default" may be used as WORKSPACE_ID.
"""

from __future__ import annotations

import argparse
import json
import sys

from . import access, db, memory, migrate


def _ws(value: str) -> str:
    return db.DEFAULT_WORKSPACE_ID if value == "default" else value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m backend.admin", description="Manage Engram workspaces.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("workspaces")
    p = sub.add_parser("create-workspace")
    p.add_argument("name")
    p = sub.add_parser("create-key")
    p.add_argument("workspace_id")
    p.add_argument("name")
    p.add_argument("--scopes", default="read", help="comma-separated: read,write,admin")
    p = sub.add_parser("keys")
    p.add_argument("workspace_id")
    p = sub.add_parser("revoke-key")
    p.add_argument("workspace_id")
    p.add_argument("key_id")
    p = sub.add_parser("set-member")
    p.add_argument("workspace_id")
    p.add_argument("email")
    p.add_argument("role", choices=access.ROLES)
    args = parser.parse_args(argv)

    migrate.upgrade()
    try:
        with db.use_actor("admin-cli"):
            if args.command == "workspaces":
                for w in memory.list_workspaces():
                    print(f"{w['id']}  {w['name']}")
            elif args.command == "create-workspace":
                print(memory.create_workspace(args.name)["id"])
            else:
                with db.use_workspace(_ws(args.workspace_id)):
                    if args.command == "create-key":
                        created = access.create_api_key(args.name, args.scopes)
                        print(f"Key {created['id']} ({', '.join(created['scopes'])}). Store it now; it is not shown again:")
                        print(created["key"])
                    elif args.command == "keys":
                        for k in access.list_api_keys():
                            state = "revoked" if k["revoked_at"] else "active"
                            print(f"{k['id']}  {state:7}  {','.join(k['scopes']):16}  {k['name']}")
                    elif args.command == "revoke-key":
                        if not access.revoke_api_key(args.key_id):
                            print("No such active key in that workspace.", file=sys.stderr)
                            return 1
                        print("Revoked.")
                    elif args.command == "set-member":
                        print(json.dumps(access.set_member(args.email, args.role), default=str))
    except (ValueError, PermissionError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    sys.exit(main())
