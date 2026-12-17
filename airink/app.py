from __future__ import annotations
import sys
import logging


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
        ],
    )


def run():
    setup_logging()
    logger = logging.getLogger("airink")

    from PySide6.QtWidgets import QApplication
    from .ui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("AirInk")
    app.setOrganizationName("AirInk")

    logger.info("Starting AirInk...")
    window = MainWindow()
    window.show()

    sys.exit(app.exec())