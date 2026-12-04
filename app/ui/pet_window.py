"""Transparent desktop pet window, AvatarState, walking, sleep/energy, and taskbar layout."""

from __future__ import annotations

import math
import time
from enum import Enum
from pathlib import Path
from typing import Callable

from PyQt6.QtCore import QPoint, QRect, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QAction, QColor, QGuiApplication, QMouseEvent, QPainter, QPixmap
from PyQt6.QtWidgets import QLabel, QMenu, QVBoxLayout, QWidget

from app.brain.groq_client import GroqClient
from app.config import AppConfig
from app.tools.builtin_tools import get_pet_status
from app.tools.registry import build_default_registry
from app.tools.reminders_store import RemindersStore
from app.tools.sticky_notes_store import StickyNotesStore
from app.ui.chat_widget import ChatWidget, ReminderPopup
from app.ui.sticky_note_window import StickyNoteWindow, clamp_sticky_position
from app.voice.tts import TTSPlayer


class AvatarState(str, Enum):
    """Supported visual states for Casper's desktop avatar."""

    IDLE = "idle"
    WALKING = "walking"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    SLEEPING = "sleeping"
    EATING = "eating"


AVATAR_FILENAMES: dict[AvatarState, str] = {
    AvatarState.IDLE: "idle.png",
    AvatarState.WALKING: "walk_1.png",
    AvatarState.LISTENING: "listening.png",
    AvatarState.THINKING: "thinking.png",
    AvatarState.SPEAKING: "speaking.png",
    AvatarState.SLEEPING: "sleeping.png",
    AvatarState.EATING: "eating.png",
}

LEFT_WALK_FILENAMES: tuple[str, ...] = tuple(f"walk_{i}.png" for i in range(1, 5))
RIGHT_WALK_FILENAMES: tuple[str, ...] = tuple(f"walk_{i}.png" for i in range(5, 9))
WALK_FRAME_FILENAMES: tuple[str, ...] = LEFT_WALK_FILENAMES + RIGHT_WALK_FILENAMES
CLICK_DRAG_THRESHOLD_PX = 5


def compute_taskbar_position(
    available_geo: QRect,
    pet_width: int,
    pet_height: int,
    preferred_x: int | None = None,
) -> QPoint:
    """Compute Casper's position resting right above the OS taskbar within screen bounds."""
    min_x = available_geo.left()
    max_x = max(min_x, available_geo.right() - pet_width + 1)
    default_x = available_geo.left() + (available_geo.width() - pet_width) // 2
    target_x = default_x if preferred_x is None else preferred_x
    clamped_x = max(min_x, min(target_x, max_x))
    y = available_geo.bottom() - pet_height + 1
    return QPoint(clamped_x, y)


def compute_chat_popup_position(
    available_geo: QRect,
    pet_geo: QRect,
    popup_size: QSize,
    gap: int = 8,
) -> QPoint:
    """Position the chat popup cleanly above Casper, clamped inside available_geo."""
    min_x = available_geo.left()
    max_x = max(min_x, available_geo.right() - popup_size.width() + 1)
    centered_x = pet_geo.center().x() - popup_size.width() // 2
    x = max(min_x, min(centered_x, max_x))

    y = pet_geo.top() - popup_size.height() - gap
    if y < available_geo.top():
        y = available_geo.top()
    return QPoint(x, y)


class PetStateController:
    """Manages Casper's avatar state, 8-frame walking, energy (0-100), and idle sleep timer."""

    def __init__(
        self,
        initial_energy: int = 85,
        idle_seconds: int = 20,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.energy = max(0, min(100, initial_energy))
        self.idle_seconds = max(1, idle_seconds)
        self._clock = clock
        self.state = AvatarState.IDLE
        self.last_activity_at = self._clock()
        self.walk_frame_index = 0
        self.walk_direction = 1  # 1 = right, -1 = left

    def record_activity(self) -> AvatarState:
        """Reset idle timer and wake Casper if currently sleeping."""
        self.last_activity_at = self._clock()
        if self.state == AvatarState.SLEEPING:
            self.state = AvatarState.IDLE
        return self.state

    def wake_up(self) -> AvatarState:
        """Explicitly wake Casper from sleep to IDLE."""
        self.last_activity_at = self._clock()
        if self.state == AvatarState.SLEEPING:
            self.state = AvatarState.IDLE
        return self.state

    def consume_energy(self, amount: int = 1) -> int:
        """Decrease energy by amount, clamped to [0, 100]."""
        self.energy = max(0, min(100, self.energy - max(0, amount)))
        return self.energy

    def feed_dry_food(self, boost: int = 25) -> AvatarState:
        """Switch to EATING, increase energy up to 100, and reset idle timer."""
        self.last_activity_at = self._clock()
        self.energy = max(0, min(100, self.energy + max(0, boost)))
        self.state = AvatarState.EATING
        return self.state

    def set_state(self, new_state: AvatarState) -> AvatarState:
        """Transition directly to a specific AvatarState."""
        self.state = new_state
        return self.state

    def advance_walk_frame(self) -> int:
        """Advance to the next frame in the 4-frame directional walk cycle (0..3)."""
        self.walk_frame_index = (self.walk_frame_index + 1) % 4
        return self.walk_frame_index

    def check_idle(self) -> AvatarState:
        """Switch to SLEEPING if inactive for idle_seconds while idle/listening/walking."""
        elapsed = self._clock() - self.last_activity_at
        if elapsed >= self.idle_seconds and self.state in (
            AvatarState.IDLE,
            AvatarState.LISTENING,
            AvatarState.WALKING,
        ):
            self.state = AvatarState.SLEEPING
        return self.state


def speaking_duration_ms(reply_text: str) -> int:
    """Calculate a natural speaking animation duration proportional to reply length."""
    return max(1500, min(6000, len(reply_text) * 40))


def _create_fallback_pixmap(size: int, state: AvatarState) -> QPixmap:
    """Draw a simple apricot cat placeholder if sprite PNGs are missing."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setBrush(QColor("#F4A261"))
    painter.setPen(QColor("#5C3D2E"))
    margin = max(4, size // 8)
    painter.drawRoundedRect(margin, margin, size - 2 * margin, size - 2 * margin, 12, 12)
    painter.setPen(QColor("#2B1E16"))
    painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, state.value[:4])
    painter.end()
    return pixmap


class PetWindow(QWidget):
    """Frameless, transparent, always-on-top taskbar desktop pet window for Casper."""

    _sticky_sync_requested = pyqtSignal()

    def __init__(self, config: AppConfig, ai_client: GroqClient) -> None:
        super().__init__()
        self.config = config
        self.controller = PetStateController(
            initial_energy=config.initial_energy,
            idle_seconds=config.idle_seconds,
        )
        self._pixmaps = self._load_pixmaps(config.assets_dir, config.pet_size)
        self._left_walk_frames = self._load_walk_sequence(
            config.assets_dir, LEFT_WALK_FILENAMES, config.pet_size
        )
        self._right_walk_frames = self._load_walk_sequence(
            config.assets_dir, RIGHT_WALK_FILENAMES, config.pet_size
        )

        self._press_global_pos: QPoint | None = None
        self._drag_offset: QPoint | None = None
        self._drag_moved = False
        self._bob_phase = 0.0
        self._chat_visible = False
        self._wander_ticks = 0
        self._just_woke_from_sleep = False

        self._configure_window()
        self.reminders_store = RemindersStore(config.reminders_file)
        self.sticky_store = StickyNotesStore(
            config.sticky_notes_file, max_visible=config.max_visible_stickies
        )
        self._sticky_windows: dict[str, StickyNoteWindow] = {}
        self._sticky_sync_requested.connect(self._sync_sticky_windows)
        self._due_reminder_queue: list[dict] = []
        if getattr(ai_client, "tool_registry", None) is None:
            ai_client.tool_registry = build_default_registry(
                config,
                status_provider=lambda: get_pet_status(
                    self.controller.energy,
                    self.controller.state.value,
                ),
                reminders_store=self.reminders_store,
                ai_client=ai_client,
                sticky_store=self.sticky_store,
                on_sticky_change=self._sticky_sync_requested.emit,
            )
        self._build_tts()
        self._build_ui(ai_client)
        self._position_on_taskbar()
        self._setup_timers()
        self._refresh_avatar()
        self._sync_sticky_windows()

    def _build_tts(self) -> None:
        self.tts_player = TTSPlayer(
            voice_ar=self.config.tts_voice_ar,
            voice_en=self.config.tts_voice_en,
            default_language=self.config.default_language,
            enabled=self.config.tts_enabled,
            parent=self,
        )
        self.tts_player.playback_started.connect(self._on_tts_playback_started)
        self.tts_player.playback_finished.connect(self._on_tts_playback_finished)
        self.tts_player.playback_failed.connect(self._on_tts_playback_failed)

    def _configure_window(self) -> None:
        self.setWindowTitle("Casper")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

    def _build_ui(self, ai_client: GroqClient) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 0)
        layout.setSpacing(0)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        sprite_size = self.config.pet_size
        self.sprite_container = QWidget(self)
        self.sprite_container.setFixedSize(sprite_size, sprite_size + 4)

        self.sprite_label = QLabel(self.sprite_container)
        self.sprite_label.setFixedSize(sprite_size, sprite_size)
        self.sprite_label.move(0, 2)
        self.sprite_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.sprite_label.setToolTip(
            "Click to chat • Drag to move • Right-click for menu"
        )

        layout.addWidget(self.sprite_container)
        self.adjustSize()

        # Floating chat popup positioned above Casper when opened
        self.chat_widget = ChatWidget(
            ai_client=ai_client,
            default_language=self.config.default_language,
            initial_energy=self.controller.energy,
            tts_enabled=self.config.tts_enabled,
            groq_api_key=self.config.groq_api_key,
            stt_provider=self.config.stt_provider,
            whisper_model=self.config.whisper_model,
            parent=None,
        )
        self.chat_widget.message_submitted.connect(self._on_message_submitted)
        self.chat_widget.reply_received.connect(self._on_reply_received)
        self.chat_widget.reply_failed.connect(self._on_reply_failed)
        self.chat_widget.dry_food_requested.connect(self._on_dry_food_requested)
        self.chat_widget.user_interacted.connect(self._on_user_interacted)
        self.chat_widget.recording_started.connect(self._on_recording_started)
        self.chat_widget.recording_stopped.connect(self._on_recording_stopped)
        self.chat_widget.stt_failed.connect(self._on_reply_failed)
        self.chat_widget.tts_toggled.connect(self._on_tts_toggled)
        self.chat_widget.confirmation_requested.connect(self._on_confirmation_requested)
        self.chat_widget.confirmation_confirmed.connect(self._on_confirmation_confirmed)
        self.chat_widget.confirmation_cancelled.connect(self._on_reply_failed)
        self.chat_widget.wake_up_requested.connect(self._on_wake_up_requested)
        self.chat_widget.reminder_done.connect(self._on_reminder_done)
        self.chat_widget.reminder_snoozed.connect(self._on_reminder_snoozed)
        self.chat_widget.reminder_dismissed.connect(self._on_reminder_dismissed)
        self.chat_widget.hide()

        # Floating due-reminder pop-up message above Casper
        self.reminder_popup = ReminderPopup(default_language=self.config.default_language)
        self.reminder_popup.done_clicked.connect(self._on_reminder_done)
        self.reminder_popup.snooze_clicked.connect(self._on_reminder_snoozed)
        self.reminder_popup.dismiss_clicked.connect(self._on_reminder_dismissed)
        self.reminder_popup.hide()

    def _available_geometry(self) -> QRect:
        screen = self.screen() or QGuiApplication.primaryScreen()
        if screen is not None:
            return screen.availableGeometry()
        return QRect(0, 0, 1280, 720)

    def _position_on_taskbar(self) -> None:
        geo = self._available_geometry()
        pos = compute_taskbar_position(
            available_geo=geo,
            pet_width=self.width(),
            pet_height=self.height(),
            preferred_x=None,
        )
        self.move(pos)

    def _position_chat_popup(self) -> None:
        self.chat_widget.adjustSize()
        geo = self._available_geometry()
        pos = compute_chat_popup_position(
            available_geo=geo,
            pet_geo=self.frameGeometry(),
            popup_size=self.chat_widget.size(),
        )
        self.chat_widget.move(pos)

    def _setup_timers(self) -> None:
        # Gentle breathing/bobbing animation (~25 FPS)
        self._anim_timer = QTimer(self)
        self._anim_timer.timeout.connect(self._on_anim_tick)
        self._anim_timer.start(40)

        # 8-frame walking timer (~8 FPS)
        self._walk_timer = QTimer(self)
        self._walk_timer.timeout.connect(self._on_walk_tick)
        self._walk_timer.start(120)

        # Autonomous IDLE <-> WALKING toggle every 1 second
        self._wander_timer = QTimer(self)
        self._wander_timer.timeout.connect(self._on_wander_tick)
        self._wander_timer.start(1000)

        # Idle-to-sleep check every 1 second
        self._idle_timer = QTimer(self)
        self._idle_timer.timeout.connect(self._on_idle_tick)
        self._idle_timer.start(1000)

        # Passive energy decay every 60 seconds
        self._energy_timer = QTimer(self)
        self._energy_timer.timeout.connect(self._on_energy_decay_tick)
        self._energy_timer.start(60_000)

        # One-shot timer for temporary SPEAKING / EATING states
        self._transient_timer = QTimer(self)
        self._transient_timer.setSingleShot(True)
        self._transient_timer.timeout.connect(self._return_to_idle)

        # Lightweight due-reminder watcher every 15 seconds
        self._reminder_timer = QTimer(self)
        self._reminder_timer.timeout.connect(self._on_reminder_tick)
        self._reminder_timer.start(15_000)

    def _scale_crisp(self, pixmap: QPixmap, size: int) -> QPixmap:
        return pixmap.scaled(
            size,
            size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )

    def _load_pixmaps(self, assets_dir: Path, size: int) -> dict[AvatarState, QPixmap]:
        """Load and nearest-neighbor scale all avatar sprites with graceful fallback."""
        loaded: dict[AvatarState, QPixmap] = {}
        idle_path = assets_dir / AVATAR_FILENAMES[AvatarState.IDLE]
        idle_pixmap: QPixmap | None = None

        if idle_path.exists():
            pm = QPixmap(str(idle_path))
            if not pm.isNull():
                idle_pixmap = self._scale_crisp(pm, size)

        for state, filename in AVATAR_FILENAMES.items():
            path = assets_dir / filename
            pm = QPixmap(str(path)) if path.exists() else QPixmap()
            if not pm.isNull():
                loaded[state] = self._scale_crisp(pm, size)
            elif idle_pixmap is not None:
                loaded[state] = idle_pixmap
            else:
                loaded[state] = _create_fallback_pixmap(size, state)

        return loaded

    def _load_walk_sequence(
        self, assets_dir: Path, filenames: tuple[str, ...], size: int
    ) -> list[QPixmap]:
        """Load a directional walk frame sequence with crisp scaling and idle fallback."""
        fallback = self._pixmaps[AvatarState.IDLE]
        frames: list[QPixmap] = []

        for filename in filenames:
            path = assets_dir / filename
            pm = QPixmap(str(path)) if path.exists() else QPixmap()
            frames.append(self._scale_crisp(pm, size) if not pm.isNull() else fallback)

        return frames

    def _refresh_avatar(self) -> None:
        """Update sprite pixmap, energy bar, and status label."""
        state = self.controller.state
        if state == AvatarState.WALKING:
            frames = (
                self._right_walk_frames
                if self.controller.walk_direction < 0
                else self._left_walk_frames
            )
            pm = frames[self.controller.walk_frame_index % len(frames)]
            self.sprite_label.setPixmap(pm)
        else:
            self.sprite_label.setPixmap(self._pixmaps[state])

        self.chat_widget.set_energy(self.controller.energy)
        status_map = {
            AvatarState.IDLE: "",
            AvatarState.WALKING: "",
            AvatarState.LISTENING: "Listening...",
            AvatarState.THINKING: "Thinking...",
            AvatarState.SPEAKING: "Speaking...",
            AvatarState.SLEEPING: "Zzz... (Sleeping)",
            AvatarState.EATING: "Nom nom! Eating dry food...",
        }
        self.chat_widget.set_status(status_map.get(state, ""))

    def _pause_walking(self) -> None:
        if self.controller.state == AvatarState.WALKING:
            self.controller.set_state(AvatarState.IDLE)
            self._wander_ticks = 0
            self._refresh_avatar()

    def _on_anim_tick(self) -> None:
        state = self.controller.state
        if state == AvatarState.WALKING:
            self.sprite_label.move(0, 2)
            return
        step = 0.06 if state == AvatarState.SLEEPING else 0.14
        amplitude = 1.0 if state == AvatarState.SLEEPING else 2.0
        self._bob_phase = (self._bob_phase + step) % (2 * math.pi)
        y_offset = int(round(2 + math.sin(self._bob_phase) * amplitude))
        self.sprite_label.move(0, y_offset)

    def _on_walk_tick(self) -> None:
        if (
            self.controller.state != AvatarState.WALKING
            or self._chat_visible
            or self._drag_offset is not None
        ):
            return

        geo = self._available_geometry()
        min_x = geo.left()
        max_x = max(min_x, geo.right() - self.width() + 1)

        next_x = self.x() + (self.controller.walk_direction * 3)
        if next_x <= min_x:
            next_x = min_x
            self.controller.walk_direction = 1
        elif next_x >= max_x:
            next_x = max_x
            self.controller.walk_direction = -1

        y = geo.bottom() - self.height() + 1
        self.move(next_x, y)
        if not self.reminder_popup.isHidden():
            self._position_reminder_popup()
        self.controller.advance_walk_frame()
        self._refresh_avatar()

    def _on_wander_tick(self) -> None:
        if self._chat_visible or self._drag_offset is not None:
            return
        state = self.controller.state
        if state not in (AvatarState.IDLE, AvatarState.WALKING):
            self._wander_ticks = 0
            return

        self._wander_ticks += 1
        if state == AvatarState.IDLE and self._wander_ticks >= 4:
            self._wander_ticks = 0
            self.controller.set_state(AvatarState.WALKING)
            self._refresh_avatar()
        elif state == AvatarState.WALKING and self._wander_ticks >= 6:
            self._wander_ticks = 0
            self.controller.set_state(AvatarState.IDLE)
            self._refresh_avatar()

    def _on_idle_tick(self) -> None:
        prev = self.controller.state
        curr = self.controller.check_idle()
        if curr != prev:
            self._wander_ticks = 0
            self._refresh_avatar()

    def _on_energy_decay_tick(self) -> None:
        self.controller.consume_energy(1)
        self.chat_widget.set_energy(self.controller.energy)

    def _on_user_interacted(self) -> None:
        prev = self.controller.state
        curr = self.controller.record_activity()
        if prev == AvatarState.SLEEPING and curr != AvatarState.SLEEPING:
            self._just_woke_from_sleep = True
        if curr != prev:
            self._refresh_avatar()

    def _on_dry_food_requested(self) -> None:
        self._pause_walking()
        self.controller.feed_dry_food(boost=25)
        self._refresh_avatar()
        self._transient_timer.start(2500)

    def _on_message_submitted(self, text: str) -> None:
        self._transient_timer.stop()
        self._pause_walking()
        was_sleeping = self.controller.state == AvatarState.SLEEPING
        self.controller.record_activity()
        woke_flag = was_sleeping or self._just_woke_from_sleep
        self._just_woke_from_sleep = False
        pre_state = self.controller.state.value
        self.controller.consume_energy(2)
        self.controller.set_state(AvatarState.THINKING)
        self._refresh_avatar()
        self.chat_widget.send_to_groq(
            text,
            self.controller.energy,
            pet_state=pre_state,
            woke_from_sleep=woke_flag,
            tts_enabled=self.tts_player.enabled,
        )

    def _on_recording_started(self) -> None:
        self._transient_timer.stop()
        self.tts_player.stop()
        self._pause_walking()
        self.controller.record_activity()
        self.controller.set_state(AvatarState.LISTENING)
        self._refresh_avatar()

    def _on_recording_stopped(self) -> None:
        self._pause_walking()
        self.controller.record_activity()
        self.controller.set_state(AvatarState.THINKING)
        self._refresh_avatar()

    def _on_confirmation_requested(self) -> None:
        self._pause_walking()
        self.controller.record_activity()
        self.controller.set_state(AvatarState.IDLE)
        self._refresh_avatar()
        self._position_chat_popup()

    def _on_confirmation_confirmed(self) -> None:
        self._pause_walking()
        self.controller.record_activity()
        self.controller.set_state(AvatarState.THINKING)
        self._refresh_avatar()

    def _on_wake_up_requested(self) -> None:
        self._transient_timer.stop()
        self._pause_walking()
        if self.controller.state == AvatarState.SLEEPING:
            self._just_woke_from_sleep = True
        self.controller.wake_up()
        self.controller.set_state(AvatarState.IDLE)
        self._refresh_avatar()
        if not self._chat_visible:
            self._chat_visible = True
            self._position_chat_popup()
            self.chat_widget.show()
            self.chat_widget.raise_()
        self.chat_widget.input_box.setFocus()

    def _on_reminder_tick(self) -> None:
        due = self.reminders_store.pop_due_reminders()
        if not due:
            return
        self._due_reminder_queue.extend(due)
        if self.reminder_popup.isHidden():
            self._present_next_due_reminder()

    def _position_reminder_popup(self) -> None:
        geo = self._available_geometry()
        anchor_geo = self.chat_widget.frameGeometry() if self._chat_visible else self.frameGeometry()
        pos = compute_chat_popup_position(
            available_geo=geo,
            pet_geo=anchor_geo,
            popup_size=self.reminder_popup.size(),
        )
        self.reminder_popup.move(pos)

    def _present_next_due_reminder(self) -> None:
        if not self._due_reminder_queue:
            return
        reminder = self._due_reminder_queue.pop(0)

        # Log in chat history and show the floating pop-up message without opening chat
        # or interrupting sleeping / walking / active chatting states.
        title = str(reminder.get("title", "Reminder"))
        self.chat_widget.append_message("Casper", f"⏰ Reminder: {title}", is_casper=True)
        self.reminder_popup.show_reminder(reminder)
        self._position_reminder_popup()
        self.reminder_popup.raise_()

    def _on_reminder_done(self, reminder_id: str) -> None:
        try:
            self.reminders_store.complete_reminder(reminder_id)
        except Exception:
            pass
        self._present_next_due_reminder()

    def _on_reminder_snoozed(self, reminder_id: str, minutes: int) -> None:
        try:
            self.reminders_store.snooze_reminder(reminder_id, minutes=minutes)
        except Exception:
            pass
        self._present_next_due_reminder()

    def _on_reminder_dismissed(self, _reminder_id: str) -> None:
        self._present_next_due_reminder()

    # --- Desktop Sticky Notes Lifecycle ---

    def _sync_sticky_windows(self) -> None:
        """Sync visible StickyNoteWindow instances with StickyNotesStore."""
        visible_items = self.sticky_store.list_stickies(visible_only=True)
        visible_ids = {str(item["id"]) for item in visible_items}

        # Hide & remove windows no longer visible
        for sid in list(self._sticky_windows.keys()):
            if sid not in visible_ids:
                win = self._sticky_windows.pop(sid)
                win.hide()
                win.close()

        geo = self._available_geometry()
        for idx, item in enumerate(visible_items):
            sid = str(item["id"])
            if item.get("x") is None or item.get("y") is None:
                default_x = geo.right() - 240 - (idx * 24)
                default_y = geo.top() + 40 + (idx * 32)
                pos = clamp_sticky_position(geo, default_x, default_y, 220, 150)
                item = self.sticky_store.update_sticky(sid, x=pos.x(), y=pos.y())

            win = self._sticky_windows.get(sid)
            if win is None:
                win = StickyNoteWindow(item)
                win.moved.connect(self._on_sticky_moved)
                win.text_edited.connect(self._on_sticky_text_edited)
                win.pin_toggled.connect(self._on_sticky_pin_toggled)
                win.closed_clicked.connect(self._on_sticky_closed)
                self._sticky_windows[sid] = win
            else:
                win.update_from_data(item)

            if not win.isVisible():
                win.show()

    def _on_sticky_moved(self, sticky_id: str, x: int, y: int) -> None:
        try:
            self.sticky_store.update_sticky(sticky_id, x=x, y=y)
        except Exception:
            pass

    def _on_sticky_text_edited(self, sticky_id: str, new_text: str) -> None:
        try:
            self.sticky_store.update_sticky(sticky_id, text=new_text)
        except Exception:
            pass

    def _on_sticky_pin_toggled(self, sticky_id: str, pinned: bool) -> None:
        try:
            self.sticky_store.update_sticky(sticky_id, pinned=pinned)
        except Exception:
            pass

    def _on_sticky_closed(self, sticky_id: str) -> None:
        try:
            self.sticky_store.update_sticky(sticky_id, visible=False)
        except Exception:
            pass
        self._sticky_windows.pop(sticky_id, None)

    def _on_tts_toggled(self, enabled: bool) -> None:
        self.tts_player.set_enabled(enabled)
        if not enabled and self.controller.state == AvatarState.SPEAKING:
            self.controller.set_state(AvatarState.IDLE)
            self._refresh_avatar()

    def _on_tts_playback_started(self) -> None:
        self._transient_timer.stop()
        self._pause_walking()
        self.controller.record_activity()
        self.controller.set_state(AvatarState.SPEAKING)
        self._refresh_avatar()

    def _on_tts_playback_finished(self) -> None:
        self.controller.record_activity()
        if self.controller.state == AvatarState.SPEAKING:
            self.controller.set_state(AvatarState.IDLE)
            self._refresh_avatar()

    def _on_tts_playback_failed(self, _error: str) -> None:
        if self.controller.state in (AvatarState.THINKING, AvatarState.SPEAKING):
            self.controller.set_state(AvatarState.IDLE)
            self._refresh_avatar()

    def _on_reply_received(self, reply: str) -> None:
        self.controller.record_activity()
        if self.tts_player.enabled:
            self.tts_player.speak(reply)
            return
        self.controller.set_state(AvatarState.SPEAKING)
        self._refresh_avatar()
        self._transient_timer.start(speaking_duration_ms(reply))

    def _on_reply_failed(self, _error: str) -> None:
        self.controller.set_state(AvatarState.IDLE)
        self._refresh_avatar()

    def _return_to_idle(self) -> None:
        if self.controller.state in (AvatarState.SPEAKING, AvatarState.EATING):
            self.controller.set_state(AvatarState.IDLE)
            self._refresh_avatar()

    # --- Mouse dragging, click-to-chat & context menu ---

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            global_pos = event.globalPosition().toPoint()
            self._press_global_pos = global_pos
            self._drag_offset = global_pos - self.frameGeometry().topLeft()
            self._drag_moved = False
            self._pause_walking()
            self._on_user_interacted()
            event.accept()
            return
        if event.button() == Qt.MouseButton.RightButton:
            self._pause_walking()
            self._on_user_interacted()
            self._show_context_menu(event.globalPosition().toPoint())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            global_pos = event.globalPosition().toPoint()
            if self._press_global_pos is not None:
                delta = global_pos - self._press_global_pos
                if delta.manhattanLength() >= CLICK_DRAG_THRESHOLD_PX:
                    self._drag_moved = True
            if self._drag_moved:
                geo = self._available_geometry()
                target = global_pos - self._drag_offset
                min_x = geo.left()
                max_x = max(min_x, geo.right() - self.width() + 1)
                min_y = geo.top()
                max_y = max(min_y, geo.bottom() - self.height() + 1)
                self.move(
                    max(min_x, min(target.x(), max_x)),
                    max(min_y, min(target.y(), max_y)),
                )
                if self._chat_visible:
                    self._position_chat_popup()
                if not self.reminder_popup.isHidden():
                    self._position_reminder_popup()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._drag_offset is not None:
            was_click = not self._drag_moved
            self._press_global_pos = None
            self._drag_offset = None
            self._drag_moved = False
            if was_click:
                self._toggle_chat_panel()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _toggle_chat_panel(self) -> None:
        self._chat_visible = not self._chat_visible
        if self._chat_visible:
            self._pause_walking()
            self._position_chat_popup()
            self.chat_widget.show()
            self.chat_widget.raise_()
            self.chat_widget.input_box.setFocus()
        else:
            self.chat_widget.hide()

    def _on_reminder_tick(self) -> None:
        due = self.reminders_store.pop_due_reminders()
        if not due:
            return
        self._due_reminder_queue.extend(due)
        if self.reminder_popup.isHidden():
            self._present_next_due_reminder()

    def _position_reminder_popup(self) -> None:
        geo = self._available_geometry()
        anchor_geo = self.chat_widget.frameGeometry() if self._chat_visible else self.frameGeometry()
        pos = compute_chat_popup_position(
            available_geo=geo,
            pet_geo=anchor_geo,
            popup_size=self.reminder_popup.size(),
        )
        self.reminder_popup.move(pos)

    def _present_next_due_reminder(self) -> None:
        if not self._due_reminder_queue:
            return
        reminder = self._due_reminder_queue.pop(0)

        # Log in chat history and show the floating pop-up message without opening chat
        # or interrupting sleeping / walking / active chatting states.
        title = str(reminder.get("title", "Reminder"))
        self.chat_widget.append_message("Casper", f"⏰ Reminder: {title}", is_casper=True)
        self.reminder_popup.show_reminder(reminder)
        self._position_reminder_popup()
        self.reminder_popup.raise_()

    def _on_reminder_done(self, reminder_id: str) -> None:
        try:
            self.reminders_store.complete_reminder(reminder_id)
        except Exception:
            pass
        self._present_next_due_reminder()

    def _on_reminder_snoozed(self, reminder_id: str, minutes: int) -> None:
        try:
            self.reminders_store.snooze_reminder(reminder_id, minutes=minutes)
        except Exception:
            pass
        self._present_next_due_reminder()

    def _on_reminder_dismissed(self, _reminder_id: str) -> None:
        self._present_next_due_reminder()

    # --- Desktop Sticky Notes Lifecycle ---

    def _sync_sticky_windows(self) -> None:
        """Sync visible StickyNoteWindow instances with StickyNotesStore."""
        visible_items = self.sticky_store.list_stickies(visible_only=True)
        visible_ids = {str(item["id"]) for item in visible_items}

        # Hide & remove windows no longer visible
        for sid in list(self._sticky_windows.keys()):
            if sid not in visible_ids:
                win = self._sticky_windows.pop(sid)
                win.hide()
                win.close()

        geo = self._available_geometry()
        for idx, item in enumerate(visible_items):
            sid = str(item["id"])
            if item.get("x") is None or item.get("y") is None:
                default_x = geo.right() - 240 - (idx * 24)
                default_y = geo.top() + 40 + (idx * 32)
                pos = clamp_sticky_position(geo, default_x, default_y, 220, 150)
                item = self.sticky_store.update_sticky(sid, x=pos.x(), y=pos.y())

            win = self._sticky_windows.get(sid)
            if win is None:
                win = StickyNoteWindow(item)
                win.moved.connect(self._on_sticky_moved)
                win.text_edited.connect(self._on_sticky_text_edited)
                win.pin_toggled.connect(self._on_sticky_pin_toggled)
                win.closed_clicked.connect(self._on_sticky_closed)
                self._sticky_windows[sid] = win
            else:
                win.update_from_data(item)

            if not win.isVisible():
                win.show()

    def _on_sticky_moved(self, sticky_id: str, x: int, y: int) -> None:
        try:
            self.sticky_store.update_sticky(sticky_id, x=x, y=y)
        except Exception:
            pass

    def _on_sticky_text_edited(self, sticky_id: str, new_text: str) -> None:
        try:
            self.sticky_store.update_sticky(sticky_id, text=new_text)
        except Exception:
            pass

    def _on_sticky_pin_toggled(self, sticky_id: str, pinned: bool) -> None:
        try:
            self.sticky_store.update_sticky(sticky_id, pinned=pinned)
        except Exception:
            pass

    def _on_sticky_closed(self, sticky_id: str) -> None:
        try:
            self.sticky_store.update_sticky(sticky_id, visible=False)
        except Exception:
            pass
        self._sticky_windows.pop(sticky_id, None)

    def _show_context_menu(self, global_pos: QPoint) -> None:
        menu = QMenu(self)
        toggle_action = QAction(
            "Hide Chat" if self._chat_visible else "Show Chat",
            self,
        )
        toggle_action.triggered.connect(self._toggle_chat_panel)

        feed_action = QAction("Feed Dry Food", self)
        feed_action.triggered.connect(self._on_dry_food_requested)

        wake_action = QAction("Wake Up", self)
        wake_action.triggered.connect(self._on_user_interacted)

        quit_action = QAction("Quit Casper", self)
        quit_action.triggered.connect(self.close)

        menu.addAction(toggle_action)
        menu.addAction(feed_action)
        menu.addAction(wake_action)
        menu.addSeparator()
        menu.addAction(quit_action)
        menu.exec(global_pos)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._anim_timer.stop()
        self._walk_timer.stop()
        self._wander_timer.stop()
        self._idle_timer.stop()
        self._energy_timer.stop()
        self._transient_timer.stop()
        self._reminder_timer.stop()
        self.tts_player.shutdown()
        for sticky_win in list(self._sticky_windows.values()):
            sticky_win.close()
        self._sticky_windows.clear()
        self.reminder_popup.close()
        self.chat_widget.shutdown()
        self.chat_widget.close()
        super().closeEvent(event)
