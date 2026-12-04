"""Application entry point for Casper Desktop Pet AI Assistant."""

from __future__ import annotations

import sys

from PyQt6.QtWidgets import QApplication, QMessageBox

from app.brain.groq_client import GroqClient
from app.config import ConfigError, load_config
from app.ui.pet_window import PetWindow


def main() -> int:
    """Initialize configuration, Groq client, and the desktop pet window."""
    app = QApplication(sys.argv)
    app.setApplicationName("Casper Desktop Pet")

    try:
        config = load_config()
    except ConfigError as exc:
        QMessageBox.critical(None, "Casper Configuration Error", str(exc))
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    groq_client = GroqClient(
        api_key=config.groq_api_key,
        model=config.groq_model,
        fallback_models=config.groq_models[1:],
        default_language=config.default_language,
    )

    window = PetWindow(config=config, ai_client=groq_client)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
