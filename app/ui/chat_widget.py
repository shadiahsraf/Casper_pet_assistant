"""Compact bilingual (Arabic/English) chat panel and background Gemini worker."""

from __future__ import annotations

import html
from typing import Callable

from PyQt6.QtCore import QObject, Qt, QThread, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from app.brain.groq_client import GroqClient, GroqClientError, PendingToolConfirmation
from app.config import DEFAULT_GROQ_WHISPER_MODEL, detect_text_direction, is_rtl_language
from app.voice.stt import AudioRecorder, STTError, STTWorker


_WAKE_UP_COMMANDS = {"wake up", "wakeup", "اصحى"}


def is_wake_up_command(text: str) -> bool:
    """Return True if text is an explicit wake-up command."""
    normalized = text.strip().lower().rstrip("!.؟?")
    return normalized in _WAKE_UP_COMMANDS


class GroqWorker(QObject):
    """Runs Groq API requests in a background QThread so the UI never freezes."""

    finished = pyqtSignal(str)
    confirmation_needed = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(
        self,
        client: GroqClient,
        message: str,
        energy: int,
        pet_state: str = "idle",
        woke_from_sleep: bool = False,
        tts_enabled: bool = False,
    ) -> None:
        super().__init__()
        self._client = client
        self._message = message
        self._energy = energy
        self._pet_state = pet_state
        self._woke_from_sleep = woke_from_sleep
        self._tts_enabled = tts_enabled

    @pyqtSlot()
    def run(self) -> None:
        """Execute the Groq request and emit finished, confirmation_needed, or failed."""
        try:
            result = self._client.generate_turn(
                self._message,
                energy=self._energy,
                pet_state=self._pet_state,
                woke_from_sleep=self._woke_from_sleep,
                tts_enabled=self._tts_enabled,
            )
            if result.pending_confirmation is not None:
                self.confirmation_needed.emit(result.pending_confirmation)
            elif result.reply_text is not None:
                self.finished.emit(result.reply_text)
        except GroqClientError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # pragma: no cover - defensive guard
            self.failed.emit(f"Unexpected error: {exc}")


class ToolConfirmWorker(QObject):
    """Executes a user-confirmed tool in a background QThread."""

    finished = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, client: GroqClient, pending: PendingToolConfirmation) -> None:
        super().__init__()
        self._client = client
        self._pending = pending

    @pyqtSlot()
    def run(self) -> None:
        try:
            reply = self._client.execute_confirmed_tool(self._pending)
            self.finished.emit(reply)
        except GroqClientError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # pragma: no cover - defensive guard
            self.failed.emit(f"Unexpected error: {exc}")


class ChatWidget(QWidget):
    """Compact, translucent-friendly chat panel with RTL/LTR, energy bar, and Dry Food."""

    message_submitted = pyqtSignal(str)
    reply_received = pyqtSignal(str)
    reply_failed = pyqtSignal(str)
    dry_food_requested = pyqtSignal()
    user_interacted = pyqtSignal()
    language_changed = pyqtSignal(str)
    recording_started = pyqtSignal()
    recording_stopped = pyqtSignal()
    stt_failed = pyqtSignal(str)
    tts_toggled = pyqtSignal(bool)
    confirmation_requested = pyqtSignal()
    confirmation_confirmed = pyqtSignal()
    confirmation_cancelled = pyqtSignal()
    wake_up_requested = pyqtSignal()
    reminder_done = pyqtSignal(str)
    reminder_snoozed = pyqtSignal(str, int)
    reminder_dismissed = pyqtSignal(str)

    def __init__(
        self,
        ai_client: GroqClient,
        default_language: str = "en",
        initial_energy: int = 85,
        tts_enabled: bool = False,
        groq_api_key: str = "",
        stt_provider: str = "groq",
        whisper_model: str = DEFAULT_GROQ_WHISPER_MODEL,
        recorder: AudioRecorder | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._client = ai_client
        self._language = "ar" if is_rtl_language(default_language) else "en"
        self._tts_enabled = tts_enabled
        self._groq_api_key = groq_api_key
        self._stt_provider = stt_provider
        self._whisper_model = whisper_model
        self._recorder = recorder if recorder is not None else AudioRecorder()

        self._worker_thread: QThread | None = None
        self._worker: GroqWorker | ToolConfirmWorker | None = None
        self._stt_thread: QThread | None = None
        self._stt_worker: STTWorker | None = None
        self._pending_confirmation: PendingToolConfirmation | None = None
        self._active_reminder_id: str | None = None
        self._is_busy = False

        self._build_ui(initial_energy)
        self._apply_language_direction()
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

    def _build_ui(self, initial_energy: int) -> None:
        self.setObjectName("CasperChatPanel")
        self.setFixedWidth(310)
        self.setStyleSheet(
            """
            QWidget#CasperChatPanel {
                background-color: rgba(25, 27, 36, 232);
                border: 1px solid rgba(255, 190, 130, 110);
                border-radius: 14px;
            }
            QLabel {
                color: #F6EFE6;
                font-size: 12px;
            }
            QProgressBar {
                background-color: rgba(255, 255, 255, 28);
                border: 1px solid rgba(255, 190, 130, 80);
                border-radius: 6px;
                text-align: center;
                color: #FFF8F0;
                font-size: 11px;
                height: 16px;
            }
            QProgressBar::chunk {
                background-color: #F4A261;
                border-radius: 5px;
            }
            QTextBrowser {
                background-color: rgba(16, 18, 24, 190);
                border: 1px solid rgba(255, 255, 255, 24);
                border-radius: 10px;
                padding: 6px;
                color: #F5F5F5;
                font-size: 12px;
            }
            QLineEdit {
                background-color: rgba(255, 255, 255, 22);
                border: 1px solid rgba(255, 190, 130, 90);
                border-radius: 8px;
                padding: 6px 8px;
                color: #FFFFFF;
                font-size: 12px;
            }
            QLineEdit:focus {
                border: 1px solid #F4A261;
            }
            QPushButton {
                background-color: rgba(244, 162, 97, 210);
                color: #1B1B1F;
                border: none;
                border-radius: 8px;
                padding: 6px 10px;
                font-weight: 600;
                font-size: 11px;
            }
            QPushButton:hover {
                background-color: #F7B277;
            }
            QPushButton:disabled {
                background-color: rgba(244, 162, 97, 80);
                color: rgba(27, 27, 31, 140);
            }
            QPushButton#SecondaryBtn {
                background-color: rgba(255, 255, 255, 26);
                color: #F6EFE6;
                border: 1px solid rgba(255, 255, 255, 35);
            }
            QPushButton#SecondaryBtn:hover {
                background-color: rgba(255, 255, 255, 45);
            }
            """
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Header row: Energy bar + Dry Food button + Language toggle
        header = QHBoxLayout()
        header.setSpacing(6)

        self.energy_label = QLabel("Energy")
        self.energy_bar = QProgressBar()
        self.energy_bar.setRange(0, 100)
        self.energy_bar.setValue(initial_energy)
        self.energy_bar.setFormat("%v%")

        self.dry_food_btn = QPushButton("Dry Food")
        self.dry_food_btn.setToolTip("Feed Casper dry food (+energy)")
        self.dry_food_btn.clicked.connect(self._on_dry_food_clicked)

        self.lang_btn = QPushButton("EN")
        self.lang_btn.setObjectName("SecondaryBtn")
        self.lang_btn.setFixedWidth(34)
        self.lang_btn.setToolTip("Switch UI language (EN / AR)")
        self.lang_btn.clicked.connect(self._toggle_language)

        self.mute_btn = QPushButton("🔊" if self._tts_enabled else "🔇")
        self.mute_btn.setObjectName("SecondaryBtn")
        self.mute_btn.setFixedWidth(34)
        self.mute_btn.setToolTip("Mute / Unmute Casper's voice")
        self.mute_btn.clicked.connect(self._toggle_tts)

        header.addWidget(self.energy_label)
        header.addWidget(self.energy_bar, 1)
        header.addWidget(self.dry_food_btn)
        header.addWidget(self.mute_btn)
        header.addWidget(self.lang_btn)
        root.addLayout(header)

        # Status line (e.g., Thinking..., Sleeping..., Eating...)
        self.status_label = QLabel("")
        self.status_label.setStyleSheet("color: #F4A261; font-size: 11px;")
        root.addWidget(self.status_label)

        # Chat history display
        self.chat_log = QTextBrowser()
        self.chat_log.setOpenExternalLinks(True)
        self.chat_log.setMinimumHeight(140)
        self.chat_log.setMaximumHeight(200)
        root.addWidget(self.chat_log)

        # Inline tool confirmation bar (hidden until a confirmation-required tool is called)
        self.confirm_frame = QWidget()
        self.confirm_frame.setStyleSheet(
            "background-color: rgba(244, 162, 97, 32); "
            "border: 1px solid rgba(244, 162, 97, 140); border-radius: 8px;"
        )
        confirm_layout = QVBoxLayout(self.confirm_frame)
        confirm_layout.setContentsMargins(8, 6, 8, 6)
        confirm_layout.setSpacing(6)

        self.confirm_label = QLabel("")
        self.confirm_label.setWordWrap(True)
        confirm_layout.addWidget(self.confirm_label)

        confirm_btns = QHBoxLayout()
        confirm_btns.setSpacing(6)
        self.confirm_btn = QPushButton("Confirm")
        self.confirm_btn.clicked.connect(self._on_confirm_clicked)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("SecondaryBtn")
        self.cancel_btn.clicked.connect(self._on_cancel_clicked)
        confirm_btns.addWidget(self.confirm_btn)
        confirm_btns.addWidget(self.cancel_btn)
        confirm_layout.addLayout(confirm_btns)
        self.confirm_frame.hide()
        root.addWidget(self.confirm_frame)

        # Inline due-reminder alert card (hidden until a reminder triggers)
        self.reminder_frame = QWidget()
        self.reminder_frame.setStyleSheet(
            "background-color: rgba(100, 181, 246, 28); "
            "border: 1px solid rgba(100, 181, 246, 150); border-radius: 8px;"
        )
        reminder_layout = QVBoxLayout(self.reminder_frame)
        reminder_layout.setContentsMargins(8, 6, 8, 6)
        reminder_layout.setSpacing(6)

        self.reminder_label = QLabel("")
        self.reminder_label.setWordWrap(True)
        reminder_layout.addWidget(self.reminder_label)

        reminder_btns = QHBoxLayout()
        reminder_btns.setSpacing(6)
        self.reminder_done_btn = QPushButton("Done")
        self.reminder_done_btn.clicked.connect(self._on_reminder_done)
        self.reminder_snooze_btn = QPushButton("Snooze 10m")
        self.reminder_snooze_btn.setObjectName("SecondaryBtn")
        self.reminder_snooze_btn.clicked.connect(self._on_reminder_snooze)
        self.reminder_dismiss_btn = QPushButton("Dismiss")
        self.reminder_dismiss_btn.setObjectName("SecondaryBtn")
        self.reminder_dismiss_btn.clicked.connect(self._on_reminder_dismiss)
        reminder_btns.addWidget(self.reminder_done_btn)
        reminder_btns.addWidget(self.reminder_snooze_btn)
        reminder_btns.addWidget(self.reminder_dismiss_btn)
        reminder_layout.addLayout(reminder_btns)
        self.reminder_frame.hide()
        root.addWidget(self.reminder_frame)

        # Input row
        input_row = QHBoxLayout()
        input_row.setSpacing(6)

        self.input_box = QLineEdit()
        self.input_box.textChanged.connect(self._on_input_text_changed)
        self.input_box.returnPressed.connect(self._on_send_clicked)

        self.mic_btn = QPushButton("Mic")
        self.mic_btn.setObjectName("SecondaryBtn")
        self.mic_btn.setToolTip("Push-to-talk: click to record, click again to send")
        self.mic_btn.clicked.connect(self._on_mic_clicked)

        self.send_btn = QPushButton("Send")
        self.send_btn.clicked.connect(self._on_send_clicked)

        input_row.addWidget(self.input_box, 1)
        input_row.addWidget(self.mic_btn)
        input_row.addWidget(self.send_btn)
        root.addLayout(input_row)

    def set_energy(self, energy: int) -> None:
        """Update the energy progress bar."""
        self.energy_bar.setValue(max(0, min(100, int(energy))))

    def set_status(self, text: str) -> None:
        """Update the compact status indicator line."""
        self.status_label.setText(text)

    def append_message(self, sender: str, text: str, is_casper: bool = False) -> None:
        """Append a styled RTL/LTR-aware message bubble to the chat log."""
        direction = detect_text_direction(text, fallback_language=self._language)
        align = "right" if direction == "rtl" else "left"
        bg = "rgba(244, 162, 97, 0.18)" if is_casper else "rgba(116, 185, 255, 0.16)"
        name_color = "#F4A261" if is_casper else "#8ECAE6"
        safe_sender = html.escape(sender)
        safe_text = html.escape(text).replace("\n", "<br>")

        block = (
            f'<div dir="{direction}" style="text-align: {align}; '
            f'background-color: {bg}; border-radius: 8px; padding: 6px 8px; margin: 4px 0;">'
            f'<span style="color: {name_color}; font-weight: bold;">{safe_sender}:</span> '
            f'<span style="color: #F6EFE6;">{safe_text}</span>'
            f"</div>"
        )
        self.chat_log.append(block)
        scrollbar = self.chat_log.verticalScrollBar()
        if scrollbar is not None:
            scrollbar.setValue(scrollbar.maximum())

    def _apply_language_direction(self) -> None:
        is_ar = self._language == "ar"
        direction = Qt.LayoutDirection.RightToLeft if is_ar else Qt.LayoutDirection.LeftToRight
        self.setLayoutDirection(direction)
        self.input_box.setLayoutDirection(direction)

        if is_ar:
            self.lang_btn.setText("AR")
            self.energy_label.setText("الطاقة")
            self.dry_food_btn.setText("طعام جاف")
            self.send_btn.setText("إرسال")
            self.confirm_btn.setText("تأكيد")
            self.cancel_btn.setText("إلغاء")
            self.reminder_done_btn.setText("تم")
            self.reminder_snooze_btn.setText("تأجيل 10د")
            self.reminder_dismiss_btn.setText("إغلاق")
            self.input_box.setPlaceholderText("اكتب رسالتك لكاسبر...")
        else:
            self.lang_btn.setText("EN")
            self.energy_label.setText("Energy")
            self.dry_food_btn.setText("Dry Food")
            self.send_btn.setText("Send")
            self.confirm_btn.setText("Confirm")
            self.cancel_btn.setText("Cancel")
            self.reminder_done_btn.setText("Done")
            self.reminder_snooze_btn.setText("Snooze 10m")
            self.reminder_dismiss_btn.setText("Dismiss")
            self.input_box.setPlaceholderText("Talk to Casper...")

    def _toggle_tts(self) -> None:
        self.user_interacted.emit()
        self._tts_enabled = not self._tts_enabled
        self.mute_btn.setText("🔊" if self._tts_enabled else "🔇")
        self.tts_toggled.emit(self._tts_enabled)

    def _on_mic_clicked(self) -> None:
        if self._is_busy and not self._recorder.is_recording:
            return
        self.user_interacted.emit()

        if not self._recorder.is_recording:
            try:
                self._recorder.start()
            except STTError as exc:
                self.append_message("Casper", str(exc), is_casper=True)
                self.stt_failed.emit(str(exc))
                return
            self.mic_btn.setText("Stop")
            self.send_btn.setEnabled(False)
            self.input_box.setEnabled(False)
            self.recording_started.emit()
            return

        # Stop recording and transcribe in background
        self.mic_btn.setText("Mic")
        try:
            wav_path = self._recorder.stop()
        except STTError as exc:
            self._set_busy(False)
            self.append_message("Casper", str(exc), is_casper=True)
            self.stt_failed.emit(str(exc))
            return

        self._set_busy(True)
        self.recording_stopped.emit()
        self._start_stt_worker(wav_path)

    def _start_stt_worker(self, wav_path) -> None:
        thread = QThread(self)
        worker = STTWorker(
            wav_path=wav_path,
            groq_api_key=self._groq_api_key,
            provider=self._stt_provider,
            whisper_model=self._whisper_model,
        )
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.finished.connect(self._handle_stt_success)
        worker.failed.connect(self._handle_stt_failure)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._clear_stt_thread_ref)

        self._stt_thread = thread
        self._stt_worker = worker
        thread.start()

    def _clear_stt_thread_ref(self) -> None:
        self._stt_thread = None
        self._stt_worker = None

    def _handle_stt_success(self, text: str) -> None:
        user_name = "أنت" if detect_text_direction(text, self._language) == "rtl" else "You"
        self.append_message(user_name, text, is_casper=False)
        if self._handle_wake_up_if_matched(text):
            return
        self.message_submitted.emit(text)

    def _handle_wake_up_if_matched(self, text: str) -> bool:
        """Handle 'wake up' / 'wakeup' / 'اصحى' immediately without calling AI."""
        if not is_wake_up_command(text):
            return False
        self._set_busy(False)
        is_ar = detect_text_direction(text, self._language) == "rtl"
        casper_name = "كاسبر" if is_ar else "Casper"
        reply = (
            "أنا صاحي وجاهز! تحب نعمل إيه؟"
            if is_ar
            else "I'm awake and ready! What's next?"
        )
        self.append_message(casper_name, reply, is_casper=True)
        self.wake_up_requested.emit()
        self.input_box.setFocus()
        return True

    def _handle_stt_failure(self, error_msg: str) -> None:
        self._set_busy(False)
        self.append_message("Casper", error_msg, is_casper=True)
        self.stt_failed.emit(error_msg)

    def _toggle_language(self) -> None:
        self.user_interacted.emit()
        self._language = "en" if self._language == "ar" else "ar"
        self._client.default_language = self._language
        self._apply_language_direction()
        self.language_changed.emit(self._language)

    def _on_input_text_changed(self, text: str) -> None:
        self.user_interacted.emit()
        direction = detect_text_direction(text, fallback_language=self._language)
        qt_dir = Qt.LayoutDirection.RightToLeft if direction == "rtl" else Qt.LayoutDirection.LeftToRight
        self.input_box.setLayoutDirection(qt_dir)

    def _on_dry_food_clicked(self) -> None:
        self.user_interacted.emit()
        self.dry_food_requested.emit()

    def _on_send_clicked(self) -> None:
        if self._is_busy:
            return
        text = self.input_box.text().strip()
        if not text:
            return

        self.input_box.clear()
        self.user_interacted.emit()
        user_name = "أنت" if detect_text_direction(text, self._language) == "rtl" else "You"
        self.append_message(user_name, text, is_casper=False)

        if self._handle_wake_up_if_matched(text):
            return

        self._set_busy(True)
        self.message_submitted.emit(text)

    def send_to_groq(
        self,
        text: str,
        current_energy: int,
        *,
        pet_state: str = "idle",
        woke_from_sleep: bool = False,
        tts_enabled: bool | None = None,
    ) -> None:
        """Start a background QThread to fetch Casper's reply from Groq."""
        if self._worker_thread is not None and self._worker_thread.isRunning():
            return

        effective_tts = self._tts_enabled if tts_enabled is None else tts_enabled
        thread = QThread(self)
        worker = GroqWorker(
            self._client,
            text,
            current_energy,
            pet_state=pet_state,
            woke_from_sleep=woke_from_sleep,
            tts_enabled=effective_tts,
        )
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.finished.connect(self._handle_worker_success)
        worker.confirmation_needed.connect(self._handle_confirmation_needed)
        worker.failed.connect(self._handle_worker_failure)
        worker.finished.connect(thread.quit)
        worker.confirmation_needed.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._clear_thread_ref)

        self._worker_thread = thread
        self._worker = worker
        thread.start()

    def _handle_confirmation_needed(self, pending: PendingToolConfirmation) -> None:
        self._pending_confirmation = pending
        self.confirm_label.setText(f"Allow Casper: {pending.tool_request.summary}")
        self.confirm_frame.show()
        self.adjustSize()
        self.confirmation_requested.emit()

    def _on_confirm_clicked(self) -> None:
        pending = self._pending_confirmation
        self._pending_confirmation = None
        self.confirm_frame.hide()
        self.user_interacted.emit()
        if pending is None:
            self._set_busy(False)
            return

        self.confirmation_confirmed.emit()
        thread = QThread(self)
        worker = ToolConfirmWorker(self._client, pending)
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.finished.connect(self._handle_worker_success)
        worker.failed.connect(self._handle_worker_failure)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._clear_thread_ref)

        self._worker_thread = thread
        self._worker = worker
        thread.start()

    def _on_cancel_clicked(self) -> None:
        self._pending_confirmation = None
        self.confirm_frame.hide()
        self._set_busy(False)
        self.user_interacted.emit()
        msg = (
            "حسناً، لن أفعل ذلك."
            if self._language == "ar"
            else "Okay, I cancelled that action."
        )
        casper_name = "كاسبر" if self._language == "ar" else "Casper"
        self.append_message(casper_name, msg, is_casper=True)
        self.confirmation_cancelled.emit()

    def show_reminder_alert(self, reminder: dict) -> None:
        """Display a concise due-reminder card with Done / Snooze 10m / Dismiss."""
        self._active_reminder_id = str(reminder.get("id", ""))
        title = str(reminder.get("title", "Reminder"))
        self.reminder_label.setText(f"⏰ {title}")
        self.reminder_frame.show()
        self.adjustSize()

        is_ar = detect_text_direction(title, self._language) == "rtl"
        casper_name = "كاسبر" if is_ar else "Casper"
        msg = f"تذكير: {title}" if is_ar else f"Reminder: {title}"
        self.append_message(casper_name, msg, is_casper=True)

    def _on_reminder_done(self) -> None:
        rid = self._active_reminder_id
        self._active_reminder_id = None
        self.reminder_frame.hide()
        self.user_interacted.emit()
        if rid:
            self.reminder_done.emit(rid)

    def _on_reminder_snooze(self) -> None:
        rid = self._active_reminder_id
        self._active_reminder_id = None
        self.reminder_frame.hide()
        self.user_interacted.emit()
        if rid:
            self.reminder_snoozed.emit(rid, 10)

    def _on_reminder_dismiss(self) -> None:
        rid = self._active_reminder_id
        self._active_reminder_id = None
        self.reminder_frame.hide()
        self.user_interacted.emit()
        if rid:
            self.reminder_dismissed.emit(rid)

    def _clear_thread_ref(self) -> None:
        self._worker_thread = None
        self._worker = None

    def _handle_worker_success(self, reply: str) -> None:
        self._set_busy(False)
        casper_name = "كاسبر" if detect_text_direction(reply, self._language) == "rtl" else "Casper"
        self.append_message(casper_name, reply, is_casper=True)
        self.reply_received.emit(reply)

    def _handle_worker_failure(self, error_msg: str) -> None:
        self._set_busy(False)
        self.append_message("Casper", error_msg, is_casper=True)
        self.reply_failed.emit(error_msg)

    def _set_busy(self, busy: bool) -> None:
        self._is_busy = busy
        self.send_btn.setEnabled(not busy)
        self.input_box.setEnabled(not busy)
        self.mic_btn.setEnabled(not busy)

    def shutdown(self) -> None:
        """Wait briefly for any active worker thread on window close."""
        if self._recorder.is_recording:
            try:
                wav_path = self._recorder.stop()
                wav_path.unlink(missing_ok=True)
            except Exception:
                pass
        if self._stt_thread is not None and self._stt_thread.isRunning():
            self._stt_thread.quit()
            self._stt_thread.wait(2000)
        if self._worker_thread is not None and self._worker_thread.isRunning():
            self._worker_thread.quit()
            self._worker_thread.wait(2000)


class ReminderPopup(QWidget):
    """Standalone floating pop-up toast for due reminders right above Casper."""

    done_clicked = pyqtSignal(str)
    snooze_clicked = pyqtSignal(str, int)
    dismiss_clicked = pyqtSignal(str)

    def __init__(self, default_language: str = "en", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._language = "ar" if is_rtl_language(default_language) else "en"
        self._reminder_id: str | None = None
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        card = QWidget(self)
        card.setObjectName("CasperReminderPopup")
        card.setFixedWidth(260)
        card.setStyleSheet(
            """
            QWidget#CasperReminderPopup {
                background-color: rgba(25, 27, 36, 242);
                border: 2px solid #F4A261;
                border-radius: 12px;
            }
            QLabel {
                color: #FFF8F0;
                font-size: 12px;
            }
            QPushButton {
                background-color: #F4A261;
                color: #1B1B1F;
                border: none;
                border-radius: 7px;
                padding: 5px 8px;
                font-weight: 600;
                font-size: 11px;
            }
            QPushButton:hover { background-color: #F7B277; }
            QPushButton#SecondaryBtn {
                background-color: rgba(255, 255, 255, 28);
                color: #F6EFE6;
                border: 1px solid rgba(255, 255, 255, 40);
            }
            QPushButton#SecondaryBtn:hover { background-color: rgba(255, 255, 255, 48); }
            """
        )
        layout = QVBoxLayout(card)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        self.header_label = QLabel("⏰ Reminder")
        self.header_label.setStyleSheet("color: #F4A261; font-weight: bold; font-size: 12px;")
        self.title_label = QLabel("")
        self.title_label.setWordWrap(True)

        btns = QHBoxLayout()
        btns.setSpacing(6)
        self.done_btn = QPushButton("Done")
        self.done_btn.clicked.connect(self._on_done)
        self.snooze_btn = QPushButton("Snooze 10m")
        self.snooze_btn.setObjectName("SecondaryBtn")
        self.snooze_btn.clicked.connect(self._on_snooze)
        self.dismiss_btn = QPushButton("Dismiss")
        self.dismiss_btn.setObjectName("SecondaryBtn")
        self.dismiss_btn.clicked.connect(self._on_dismiss)

        btns.addWidget(self.done_btn)
        btns.addWidget(self.snooze_btn)
        btns.addWidget(self.dismiss_btn)

        layout.addWidget(self.header_label)
        layout.addWidget(self.title_label)
        layout.addLayout(btns)
        outer.addWidget(card)

    def show_reminder(self, reminder: dict) -> None:
        """Populate and show the floating reminder pop-up."""
        self._reminder_id = str(reminder.get("id", ""))
        title = str(reminder.get("title", "Reminder"))
        is_ar = detect_text_direction(title, self._language) == "rtl"
        self.setLayoutDirection(
            Qt.LayoutDirection.RightToLeft if is_ar else Qt.LayoutDirection.LeftToRight
        )
        self.header_label.setText("⏰ تذكير" if is_ar else "⏰ Reminder")
        self.done_btn.setText("تم" if is_ar else "Done")
        self.snooze_btn.setText("تأجيل 10د" if is_ar else "Snooze 10m")
        self.dismiss_btn.setText("إغلاق" if is_ar else "Dismiss")
        self.title_label.setText(title)
        self.adjustSize()
        self.show()
        self.raise_()

    def _on_done(self) -> None:
        rid = self._reminder_id
        self._reminder_id = None
        self.hide()
        if rid:
            self.done_clicked.emit(rid)

    def _on_snooze(self) -> None:
        rid = self._reminder_id
        self._reminder_id = None
        self.hide()
        if rid:
            self.snooze_clicked.emit(rid, 10)

    def _on_dismiss(self) -> None:
        rid = self._reminder_id
        self._reminder_id = None
        self.hide()
        if rid:
            self.dismiss_clicked.emit(rid)
