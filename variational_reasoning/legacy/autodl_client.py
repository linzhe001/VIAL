#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any

WECHAT_MESSAGE_URL = "https://www.autodl.com/api/v1/wechat/message/send"
INSTANCE_API_HOST = "https://api.autodl.com"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AutoDL helper for message sending and instance power-off.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    message_parser = subparsers.add_parser("message", help="Send a WeChat message through AutoDL.")
    message_parser.add_argument("--token", type=str, default=None, help="AutoDL developer token. Defaults to AUTODL_TOKEN.")
    message_parser.add_argument("--title", type=str, required=True, help="Message title.")
    message_parser.add_argument("--name", type=str, default=None, help="Optional experiment name.")
    message_parser.add_argument("--content", type=str, default=None, help="Optional message content.")

    power_off_parser = subparsers.add_parser("power-off", help="Power off an AutoDL instance through the Pro API.")
    power_off_parser.add_argument("--token", type=str, default=None, help="AutoDL developer token. Defaults to AUTODL_TOKEN.")
    power_off_parser.add_argument(
        "--instance-uuid",
        type=str,
        default=None,
        help="AutoDL instance UUID. Defaults to AUTODL_INSTANCE_UUID.",
    )

    return parser.parse_args()


def require_value(explicit_value: str | None, env_names: list[str], label: str) -> str:
    if explicit_value:
        return explicit_value
    for env_name in env_names:
        value = os.getenv(env_name)
        if value:
            return value
    raise SystemExit(f"Missing {label}. Set one of: {', '.join(env_names)}")


def post_json(url: str, token: str, payload: dict[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": token,
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"HTTP {exc.code}: {body}") from exc
    except urllib.error.URLError as exc:
        raise SystemExit(f"Request failed: {exc}") from exc

    try:
        parsed = json.loads(body)
    except json.JSONDecodeError:
        parsed = {"raw": body}

    if isinstance(parsed, dict) and parsed.get("code") not in (None, "Success"):
        raise SystemExit(body)
    return parsed


def main() -> int:
    args = parse_args()
    token = require_value(args.token, ["AUTODL_TOKEN", "AUTODL_API_TOKEN"], "AutoDL token")

    if args.command == "message":
        payload = {"title": args.title}
        if args.name:
            payload["name"] = args.name
        if args.content:
            payload["content"] = args.content
        response = post_json(WECHAT_MESSAGE_URL, token, payload)
    else:
        instance_uuid = require_value(
            args.instance_uuid,
            ["AUTODL_INSTANCE_UUID"],
            "AutoDL instance UUID",
        )
        response = post_json(
            f"{INSTANCE_API_HOST}/api/v1/dev/instance/pro/power_off",
            token,
            {"instance_uuid": instance_uuid},
        )

    print(json.dumps(response, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
