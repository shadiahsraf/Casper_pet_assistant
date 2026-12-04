"""Lightweight frameless desktop sticky note widget for Casper."""

from __future__ import annotations

from PyQt6.QtCore import QEvent, QPoint, QRect, Qt, pyqtSignal
from PyQt6.QtGui import QGuiApplication, QMouseEvent
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.config import detect_text_direction

_COLOR_PALETTES: dict[str, tuple[str, str, str]] = {
    # (bg_rgba, border_hex, header_bg_rgba)
    "warm_yellow": ("rgba(255, 243, 176, 242)", "#E6C253", "rgba(235, 206, 110, 140)"),
    "apricot": ("rgba(255, 224, 194, 242)", "#E59866", "rgba(244, 162, 97, 110)"),
    "mint": ("rgba(212, 245, 225, 242)", "#7DCEA0", "rgba(125, 206, 160, 110)"),
    "sky": ("rgba(214, 238, 255, 242)", "#7FB3D5", "rgba(127, 179, 213, 110)"),
    "lavender": ("rgba(235, 222, 248, 242)", "#B39DDB", "rgba(179, 157, 219, 110)"),
}


def clamp_sticky_position(available_geo: QRect, x: int, y: int, width: int, height: int) -> QPoint:
    """Clamp sticky note top-left coordinates within screen availableGeometry."""
    min_x = available_geo.left()
    max_x = max(min_x, available_geo.right() - width + 1)
    min_y = available_geo.top()
    max_y = max(min_y, available_geo.bottom() - height + 1)
    return QPoint(max(min_x, min(x, max_x)), max(min_y, min(y, max_y)))


class StickyNoteWindow(QWidget):
    """Compact (~220x150px) draggable desktop sticky note card."""

    moved = pyqtSignal(str, int, int)
    text_edited = pyqtSignal(str, str)
    pin_toggled = pyqtSignal(str, bool)
    closed_clicked = pyqtSignal(str)

    def __init__(self, sticky_data: dict, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.sticky_id = str(sticky_data.get("id", ""))
        self._color = str(sticky_data.get("color", "warm_yellow"))
        self._pinned = bool(sticky_data.get("pinned", True))
        self._editing = False
        self._drag_offset: QPoint | None = None

        self._apply_window_flags()
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedSize(220, 150)
        self._build_ui()
        self.update_from_data(sticky_data)

    def _apply_window_flags(self) -> None:
        flags = Qt.WindowType.FramelessWindowHint | Qt.WindowType.Tool
        if self._pinned:
            flags |= Qt.WindowType.WindowStaysOnTopHint
        self.setWindowFlags(flags)

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self.card = QWidget(self)
        self.card.setObjectName("StickyCard")
        card_layout = QVBoxLayout(self.card)
        card_layout.setContentsMargins(0, 0, 0, 6)
        card_layout.setSpacing(4)

        self.header = QWidget(self.card)
        self.header.setObjectName("StickyHeader")
        self.header.setFixedHeight(26)
        header_layout = QHBoxLayout(self.header)
        header_layout.setContentsMargins(8, 2, 6, 2)
        header_layout.setSpacing(4)

        self.title_lbl = QLabel("Note", self.header)
        self.title_lbl.setStyleSheet("color: #3E332A; font-size: 11px; font-weight: bold;")

        self.edit_btn = QPushButton("✎", self.header)
        self.edit_btn.setFixedSize(20, 20)
        self.edit_btn.setToolTip("Edit note")
        self.edit_btn.clicked.connect(self._toggle_edit)

        self.pin_btn = QPushButton("📌", self.header)
        self.pin_btn.setFixedSize(20, 20)
        self.pin_btn.setToolTip("Pin / Unpin on top")
        self.pin_btn.clicked.connect(self._toggle_pin)

        self.close_btn = QPushButton("×", self.header)
        self.close_btn.setFixedSize(20, 20)
        self.close_btn.setToolTip("Hide note")
        self.close_btn.clicked.connect(self._on_close_clicked)

        header_layout.addWidget(self.title_lbl, 1)
        header_layout.addWidget(self.edit_btn)
        header_layout.addWidget(self.pin_btn)
        header_layout.addWidget(self.close_btn)

        self.body_edit = QTextEdit(self.card)
        self.body_edit.setReadOnly(True)
        self.body_edit.setFrameShape(QTextEdit.Shape.NoFrame)
        self.body_edit.viewport().installEventFilter(self)

        card_layout.addWidget(self.header)
        card_layout.addWidget(self.body_edit, 1)
        outer.addWidget(self.card)

    def _apply_palette(self, color: str) -> None:
        bg, border, hdr_bg = _COLOR_PALETTES.get(color, _COLOR_PALETTES["warm_yellow"])
        self.card.setStyleSheet(
            f"""
            QWidget#StickyCard {{
                background-color: {bg};
                border: 1px solid {border};
                border-radius: 10px;
            }}
            QWidget#StickyHeader {{
                background-color: {hdr_bg};
                border-top-left-radius: 9px;
                border-top-right-radius: 9px;
            }}
            QPushButton {{
                background-color: transparent;
                color: #3E332A;
                border: none;
                border-radius: 4px;
                font-size: 11px;
                font-weight: bold;
            }}
            QPushButton:hover {{
                background-color: rgba(0, 0, 0, 22);
            }}
            QTextEdit {{
                background: transparent;
                color: #2B241E;
                font-size: 12px;
                padding: 2px 6px;
            }}
            """
        )

    def update_from_data(self, sticky_data: dict) -> None:
        """Refresh text, direction, color, pin state, and clamped position."""
        text = str(sticky_data.get("text", ""))
        self._color = str(sticky_data.get("color", self._color))
        self._apply_palette(self._color)

        if not self._editing and self.body_edit.toPlainText() != text:
            self.body_edit.setPlainText(text)
        direction = detect_text_direction(text)
        self.body_edit.setLayoutDirection(
            Qt.LayoutDirection.RightToLeft if direction == "rtl" else Qt.LayoutDirection.LeftToRight
        )

        pinned = bool(sticky_data.get("pinned", True))
        self.pin_btn.setStyleSheet("opacity: 1.0;" if pinned else "opacity: 0.45;")

        x = sticky_data.get("x")
        y = sticky_data.get("y")
        if isinstance(x, int) and isinstance(y, int):
            pos = clamp_sticky_position(
                self._available_geometry(), x, y, self.width(), self.height()
            )
            self.move(pos)

    def _available_geometry(self) -> QRect:
        screen = self.screen() or QGuiApplication.primaryScreen()
        if screen is not None:
            return screen.availableGeometry()
        return QRect(0, 0, 1280, 720)

    def _toggle_edit(self) -> None:
        self._editing = not self._editing
        if self._editing:
            self.body_edit.setReadOnly(False)
            self.body_edit.setFocus()
            self.edit_btn.setText("✓")
            self.edit_btn.setToolTip("Save note")
        else:
            self.body_edit.setReadOnly(True)
            self.edit_btn.setText("✎")
            self.edit_btn.setToolTip("Edit note")
            new_text = self.body_edit.toPlainText().strip()
            if new_text:
                self.text_edited.emit(self.sticky_id, new_text)

    def _toggle_pin(self) -> None:
        self._pinned = not self._pinned
        was_visible = self.isVisible()
        self._apply_window_flags()
        if was_visible:
            self.show()
            self.raise_()
        self.pin_toggled.emit(self.sticky_id, self._pinned)

    def _on_close_clicked(self) -> None:
        self.hide()
        self.closed_clicked.emit(self.sticky_id)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if obj is self.body_edit.viewport() and not self._editing:
            if event.type() == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
                return True
            if event.type() == QEvent.Type.MouseMove and self._drag_offset is not None:
                self._move_clamped(event.globalPosition().toPoint() - self._drag_offset)
                return True
            if event.type() == QEvent.Type.MouseButtonRelease and self._drag_offset is not None:
                self._drag_offset = None
                self.moved.emit(self.sticky_id, self.x(), self.y())
                return True
        return super().eventFilter(obj, event)

    def _move_clamped(self, target: QPoint) -> None:
        pos = clamp_sticky_position(
            self._available_geometry(),
            target.x(),
            target.y(),
            self.width(),
            self.height(),
        )
        self.move(pos)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            self._move_clamped(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._drag_offset is not None:
            self._drag_offset = None
            self.moved.emit(self.sticky_id, self.x(), self.y())
            event.accept()
            return
        super().mouseReleaseEvent(event)
