#!/usr/bin/env python3
"""Convenience launcher for BacktestAgency."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from backtest_agency.main import REQUEST_HEADING, create_agency
from backtest_agency.config import DEFAULT_KEY_PATH, DEFAULT_PROMPT_PATH, API_KEY_ENV_VAR
from head_agency.cli_args import add_key_env_argument, add_user_request_arguments
from head_agency.logging_utils import configure_logging
from head_agency.prompt_template import load_user_request_text


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run BacktestAgency once with a single message.",
    )
    parser.add_argument(
        "message",
        nargs="?",
        help="Prompt to send to BacktestAgency (omit to enter interactively)",
    )
    parser.add_argument(
        "--prompt",
        type=Path,
        default=DEFAULT_PROMPT_PATH,
        help=f"Path to the system prompt file (default: {DEFAULT_PROMPT_PATH})",
    )
    parser.add_argument(
        "--key-file",
        type=Path,
        default=DEFAULT_KEY_PATH,
        help=f"Path to the fallback API key file (default: {DEFAULT_KEY_PATH})",
    )
    add_key_env_argument(parser, default=API_KEY_ENV_VAR)
    add_user_request_arguments(parser, label="backtest brief")
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature passed to the LLM",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional model override (defaults to the client default)",
    )
    return parser


def main() -> None:
    configure_logging()
    parser = build_parser()
    args = parser.parse_args()

    user_request = load_user_request_text(
        inline=args.user_request,
        file_path=args.user_request_file,
    )

    message: Optional[str] = args.message
    if not message:
        message = input("백테스트 요청 메시지를 입력하세요: ").strip()
        if not message:
            raise SystemExit("메시지가 필요합니다.")

    if not user_request and not args.user_request and not args.user_request_file:
        inline_request = input("별도 브리핑이 있으면 입력하세요 (없으면 엔터): ").strip()
        if inline_request:
            user_request = inline_request

    agency = create_agency(
        prompt_path=args.prompt,
        key_path=args.key_file,
        key_env=args.key_env,
        temperature=args.temperature,
        model=args.model,
        user_request=user_request,
        request_heading=REQUEST_HEADING,
    )

    response = agency.respond(message)
    print(response)


if __name__ == "__main__":
    main()
