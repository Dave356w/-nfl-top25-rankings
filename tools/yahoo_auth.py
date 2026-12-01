#!/usr/bin/env python3
"""One-time Yahoo authorization: turn an app's id and secret into a refresh token.

1. Create an app at https://developer.yahoo.com/apps/create/ with
   "Fantasy Sports" read permission and redirect URI ``oob`` (or
   ``https://localhost:8080`` if Yahoo refuses ``oob``).
2. Run:  python tools/yahoo_auth.py --client-id ... --client-secret ...
3. Open the printed link, approve, and paste the code Yahoo shows (or the
   ``code=`` value from the localhost address bar) back here.
4. Save the printed refresh token as the repository secret YAHOO_REFRESH_TOKEN,
   alongside YAHOO_CLIENT_ID and YAHOO_CLIENT_SECRET. The leagues on the account
   are listed so you can set YAHOO_LEAGUE_ID if there is more than one.

The refresh token is printed to this terminal only; nothing is written to disk.
"""

from __future__ import annotations

import argparse
import base64
import getpass
import json
import sys
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline import yahoo_league as yl  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--client-id", required=True)
    parser.add_argument("--client-secret", default=None,
                        help="prompted for (hidden) when omitted")
    parser.add_argument("--redirect-uri", default="oob")
    # Newer Yahoo apps grant Fantasy access only when the link asks for it;
    # without it every Fantasy call answers 403 "not authorized".
    parser.add_argument("--scope", default="fspt-r",
                        help="OAuth scope to request (default fspt-r, Fantasy Sports read)")
    args = parser.parse_args(argv)
    secret = (args.client_secret or getpass.getpass("Client secret: ")).strip()
    # The prompt hides what was typed; the length confirms a paste landed.
    print(f"(secret received: {len(secret)} characters)")
    if not secret:
        print("No secret was entered; paste it again (Ctrl+Shift+V) at the prompt.",
              file=sys.stderr)
        return 1

    link = yl.AUTH_URL + "?" + urlencode({"client_id": args.client_id,
                                         "redirect_uri": args.redirect_uri,
                                         "response_type": "code",
                                         **({"scope": args.scope} if args.scope else {})})
    print(f"\nOpen this link, sign in and approve:\n\n  {link}\n")
    code = input("Paste the code: ").strip()
    if "code=" in code:
        code = code.split("code=", 1)[1].split("&", 1)[0]

    basic = base64.b64encode(f"{args.client_id}:{secret}".encode()).decode()
    request = Request(yl.TOKEN_URL, method="POST", data=urlencode({
        "grant_type": "authorization_code", "redirect_uri": args.redirect_uri, "code": code,
    }).encode(), headers={"Authorization": f"Basic {basic}",
                          "Content-Type": "application/x-www-form-urlencoded"})
    try:
        with urlopen(request, timeout=30) as response:
            tokens = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        print(f"\nYahoo refused the code (HTTP {exc.code}): {detail}", file=sys.stderr)
        print("\nCommon causes:\n"
              "  invalid_grant  -> the code expired or was already used: run again and\n"
              "                    paste the new code within a minute\n"
              "  invalid_client -> the client id or secret is wrong (check for a missing\n"
              "                    or extra character)\n"
              "  redirect_uri   -> the app's Redirect URI is not 'oob': pass the same\n"
              "                    value with --redirect-uri", file=sys.stderr)
        return 1
    refresh = tokens.get("refresh_token")
    if not refresh:
        print(f"No refresh token in Yahoo's answer: {sorted(tokens)}", file=sys.stderr)
        return 1

    client = yl.Client(args.client_id, secret, refresh)
    try:
        leagues = yl.parse_leagues(client.get("users;use_login=1/games;game_keys=nfl/leagues"))
    except yl.YahooError as exc:
        leagues = []
        print(f"(Could not list leagues: {exc})")
    print("\nRepository secrets to add (Settings > Secrets and variables > Actions):\n")
    print(f"  YAHOO_CLIENT_ID      {args.client_id}")
    print("  YAHOO_CLIENT_SECRET  (the secret you entered)")
    print(f"  YAHOO_REFRESH_TOKEN  {refresh}\n")
    for league in leagues:
        print(f"  league {league['league_id']:>8}  {league['name']}  (week {league['current_week']})")
    if len(leagues) > 1:
        print("\nSeveral leagues: also add YAHOO_LEAGUE_ID with the one to follow.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
