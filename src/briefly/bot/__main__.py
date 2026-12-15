"""Command line for the Telegram bot.

    python -m briefly.bot              # run the bot (long polling) with its scheduled jobs
    python -m briefly.bot --allow-any  # setup only: answer /start with the chat id

All the logic lives in ``app.py`` and ``pipeline.py``; this file checks the
configuration, sets up logging and runs the bot until Ctrl-C.
"""
import argparse
import logging

from telegram import Update
from telegram.error import InvalidToken
from telegram.ext import Application

from briefly import config
from briefly.bot.app import RedactingFormatter, build_application, build_setup_application

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"

logger = logging.getLogger("briefly.bot")


def setup_logging(verbose: bool, token: str | None) -> None:
    """INFO logs (DEBUG with -v) through a formatter that hides the bot token.

    httpx logs every request URL at INFO, and Telegram URLs contain the token,
    so httpx/httpcore are kept at WARNING (and the formatter redacts anything
    that still slips through, e.g. in a traceback).
    """
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO, format=LOG_FORMAT)
    for handler in logging.getLogger().handlers:
        handler.setFormatter(RedactingFormatter(LOG_FORMAT, token))
    for noisy in ("httpx", "httpcore", "huggingface_hub", "google_genai", "trafilatura"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.getLogger("trafilatura").setLevel(logging.ERROR)  # warns on every page it can't extract
    # APScheduler logs every job run at INFO; our jobs log their own start and result
    logging.getLogger("apscheduler").setLevel(logging.WARNING)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m briefly.bot",
        description="Run the Briefly Telegram bot: commands, scheduled ingestion and the daily digest.",
    )
    parser.add_argument(
        "--allow-any", action="store_true",
        help="setup mode: answer /start from any chat with its chat id, and nothing else",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="show debug logs")
    args = parser.parse_args()

    token = config.TELEGRAM_BOT_TOKEN
    if not token:
        parser.exit(1, "TELEGRAM_BOT_TOKEN is not set: create a bot with @BotFather and add the token to .env\n")
    if not args.allow_any:
        if config.ACCESS_MODE not in config.ACCESS_MODES:
            parser.exit(1, f"ACCESS_MODE must be one of: {', '.join(config.ACCESS_MODES)}\n")
        if config.ACCESS_MODE == "allowlist" and not (config.ALLOWED_CHAT_IDS or config.ADMIN_CHAT_IDS):
            parser.exit(1, "ALLOWED_CHAT_IDS is empty: run `python -m briefly.bot --allow-any`, send /start "
                           "to the bot to get your chat id, then add it to .env\n")
        if not config.GEMINI_API_KEY:
            parser.exit(1, "GEMINI_API_KEY is not set: add it to .env\n")

    setup_logging(args.verbose, token)

    if args.allow_any:
        print("Setup mode: send /start to the bot to get your chat id. Ctrl-C to stop.")
        run(build_setup_application(token), parser)
        return

    application = build_application(
        token,
        access_mode=config.ACCESS_MODE,
        admin_chat_ids=config.ADMIN_CHAT_IDS,
        allowed_chat_ids=config.ALLOWED_CHAT_IDS,
    )
    if config.ACCESS_MODE == "allowlist":
        audience = f"allowlist: {len(config.ALLOWED_CHAT_IDS | config.ADMIN_CHAT_IDS)} chat(s)"
    else:
        audience = f"open to up to {config.MAX_USERS} users"
    print(f"Briefly bot running ({audience}, {len(config.ADMIN_CHAT_IDS)} admin(s)). Ctrl-C to stop.")
    run(application, parser)


def run(application: Application, parser: argparse.ArgumentParser) -> None:
    """``run_polling`` with every failure turned into a short message and exit 1.

    No exception may reach Python's default excepthook: it prints the
    traceback to stderr without our redacting formatter, and some messages
    contain the token (``InvalidToken`` quotes it in full). So known errors
    get a plain message and anything else is logged with ``logger.exception``,
    which goes through ``RedactingFormatter``.
    """
    try:
        # messages (commands, text, replies) and button taps (the topic picker);
        # edits, reactions... aren't used
        application.run_polling(allowed_updates=[Update.MESSAGE, Update.CALLBACK_QUERY])
    except InvalidToken:
        parser.exit(1, "Telegram rejected TELEGRAM_BOT_TOKEN (check .env)\n")
    except RuntimeError as exc:
        # local Qdrant locks its folder: only one process can open it at a time
        if "already accessed" in str(exc):
            parser.exit(1, "Qdrant storage is in use by another process (another bot, or a CLI "
                           "in another terminal). Stop it, then retry.\n")
        logger.exception("the bot stopped on an error")
        parser.exit(1)
    except Exception:
        logger.exception("the bot stopped on an error")
        parser.exit(1)

if __name__ == "__main__":
    main()
