"""Safe tool registry and OpenAI/Groq tool schema definitions."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from app.config import AppConfig
from app.tools.builtin_tools import add_note, get_pet_status, list_notes, open_app, open_url
from app.tools.device_controls import set_brightness, set_volume
from app.tools.guardrails import GuardrailError, SafetyLevel, validate_allowed_app, validate_note_text
from app.tools.messaging_tools import (
    lookup_contact,
    resolve_whatsapp_recipient,
    save_contact,
    send_email,
    send_whatsapp_message,
    validate_email_address,
)
from app.tools.reminders_store import RemindersStore
from app.tools.reminders_tool import (
    tool_add_reminder,
    tool_cancel_reminder,
    tool_list_reminders,
    tool_snooze_reminder,
)
from app.tools.startup_tool import set_autostart
from app.tools.sticky_notes_store import VALID_STICKY_COLORS, StickyNotesStore
from app.tools.sticky_notes_tool import (
    tool_create_sticky_note,
    tool_dismiss_sticky_note,
    tool_list_sticky_notes,
    tool_toggle_sticky_notes,
)
from app.tools.summarizer_tool import (
    VALID_SUMMARY_STYLES,
    resolve_summary_path,
    summarize_and_save,
)
from app.tools.translation_tool import VALID_STYLES, translate_text


@dataclass(frozen=True)
class ToolDefinition:
    """Metadata, JSON schema, safety policy, and handler for a registered tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    safety_level: SafetyLevel
    handler: Callable[[dict[str, Any]], str]
    confirmation_check: Callable[[dict[str, Any]], tuple[bool, str]] | None = None


@dataclass(frozen=True)
class ToolCallRequest:
    """Validated tool invocation awaiting execution or user confirmation."""

    call_id: str
    name: str
    arguments: dict[str, Any]
    safety_level: SafetyLevel
    summary: str


class ToolRegistry:
    """Registry of safe, allowlisted tools for Casper."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> ToolDefinition | None:
        return self._tools.get(name)

    def get_openai_schemas(self) -> list[dict[str, Any]]:
        """Return tool schemas in OpenAI/Groq function-calling format."""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in self._tools.values()
        ]

    def inspect_call(
        self,
        call_id: str,
        name: str,
        arguments: dict[str, Any],
    ) -> ToolCallRequest:
        """Validate tool existence and build a ToolCallRequest with a summary."""
        tool = self._tools.get(name)
        if tool is None:
            raise GuardrailError(f"Unknown tool '{name}'.")

        safety_level = tool.safety_level
        summary = _format_confirmation_summary(name, arguments)
        if tool.confirmation_check is not None:
            needs_confirm, custom_summary = tool.confirmation_check(arguments)
            safety_level = (
                SafetyLevel.CONFIRMATION_REQUIRED if needs_confirm else SafetyLevel.DIRECT
            )
            if custom_summary:
                summary = custom_summary

        return ToolCallRequest(
            call_id=call_id,
            name=name,
            arguments=arguments,
            safety_level=safety_level,
            summary=summary,
        )

    def execute(self, name: str, arguments: dict[str, Any]) -> str:
        """Execute a registered tool handler and return its string result."""
        tool = self._tools.get(name)
        if tool is None:
            raise GuardrailError(f"Unknown tool '{name}'.")
        return tool.handler(arguments)


def _format_confirmation_summary(name: str, arguments: dict[str, Any]) -> str:
    if name == "open_app":
        app_name = str(arguments.get("app_name", "")).strip()
        return f"Open app '{app_name}'?"
    if name == "add_note":
        note = str(arguments.get("note_text", "")).strip()
        return f"Save note: \"{note}\"?"
    if name == "send_whatsapp_message":
        recipient = str(arguments.get("recipient", "")).strip()
        message = str(arguments.get("message", "")).strip()
        preview = message if len(message) <= 60 else message[:57] + "..."
        return f"Send WhatsApp to '{recipient}': \"{preview}\"?"
    if name == "send_email":
        to_addr = str(arguments.get("to_address", "")).strip()
        subject = str(arguments.get("subject", "")).strip()
        body = str(arguments.get("body", "")).strip()
        preview = body if len(body) <= 50 else body[:47] + "..."
        return f"Send email to '{to_addr}' | Subject: \"{subject}\" | \"{preview}\"?"
    if name == "save_contact":
        alias = str(arguments.get("alias", "")).strip()
        cname = str(arguments.get("name", "")).strip()
        phone = str(arguments.get("phone", "")).strip()
        return f"Save contact '{cname}' (alias: '{alias}', phone: {phone})?"
    if name == "set_autostart":
        enabled = bool(arguments.get("enabled", True))
        return "Enable Casper autostart on Windows login?" if enabled else "Disable Casper autostart on Windows login?"
    return f"Run tool '{name}'?"


def build_default_registry(
    config: AppConfig,
    status_provider: Callable[[], dict[str, Any]] | None = None,
    reminders_store: RemindersStore | None = None,
    ai_client: Any | None = None,
    sticky_store: StickyNotesStore | None = None,
    on_sticky_change: Callable[[], None] | None = None,
) -> ToolRegistry:
    """Build Casper's default tool registry with direct and confirmation-required tools."""
    registry = ToolRegistry()
    provider = status_provider or (lambda: get_pet_status(config.initial_energy, "idle"))
    store = reminders_store or RemindersStore(config.reminders_file)
    stickies = sticky_store or StickyNotesStore(
        config.sticky_notes_file, max_visible=config.max_visible_stickies
    )

    def _handle_get_pet_status(_args: dict[str, Any]) -> str:
        status = provider()
        return json.dumps(status, ensure_ascii=False)

    def _handle_open_url(args: dict[str, Any]) -> str:
        return open_url(str(args.get("url", "")))

    def _handle_list_notes(_args: dict[str, Any]) -> str:
        notes = list_notes(config.notes_file)
        if not notes:
            return "You have no saved notes yet."
        return json.dumps(notes, ensure_ascii=False)

    def _handle_open_app(args: dict[str, Any]) -> str:
        app_name = validate_allowed_app(str(args.get("app_name", "")), config.allowed_apps)
        return open_app(app_name, config.allowed_apps)

    def _handle_add_note(args: dict[str, Any]) -> str:
        note_text = validate_note_text(str(args.get("note_text", "")))
        return add_note(note_text, config.notes_file)

    def _handle_set_volume(args: dict[str, Any]) -> str:
        raw_level = args.get("level")
        level = int(raw_level) if raw_level is not None else None
        raw_mute = args.get("mute")
        mute = bool(raw_mute) if raw_mute is not None else None
        return set_volume(level=level, mute=mute)

    def _handle_set_brightness(args: dict[str, Any]) -> str:
        raw_level = args.get("level")
        level = int(raw_level) if raw_level is not None else None
        return set_brightness(level=level, min_brightness=config.min_brightness)

    def _handle_send_whatsapp(args: dict[str, Any]) -> str:
        return send_whatsapp_message(
            recipient=str(args.get("recipient", "")),
            message=str(args.get("message", "")),
            contacts_file=config.contacts_file,
        )

    def _handle_lookup_contact(args: dict[str, Any]) -> str:
        matches = lookup_contact(str(args.get("query", "")), config.contacts_file)
        if not matches:
            return "No matching contact found."
        return json.dumps(matches, ensure_ascii=False)

    def _handle_save_contact(args: dict[str, Any]) -> str:
        return save_contact(
            alias=str(args.get("alias", "")),
            name=str(args.get("name", "")),
            phone=str(args.get("phone", "")),
            contacts_file=config.contacts_file,
        )

    def _handle_set_autostart(args: dict[str, Any]) -> str:
        return set_autostart(bool(args.get("enabled", True)))

    def _handle_add_reminder(args: dict[str, Any]) -> str:
        return tool_add_reminder(
            store=store,
            title=str(args.get("title", "")),
            remind_at=str(args.get("remind_at", "")),
            repeat=str(args.get("repeat", "none")),
        )

    def _handle_list_reminders(args: dict[str, Any]) -> str:
        return tool_list_reminders(
            store=store,
            include_completed=bool(args.get("include_completed", False)),
        )

    def _handle_snooze_reminder(args: dict[str, Any]) -> str:
        return tool_snooze_reminder(
            store=store,
            reminder_id=str(args.get("reminder_id", "")),
            minutes=int(args.get("minutes", 10)),
        )

    def _handle_cancel_reminder(args: dict[str, Any]) -> str:
        return tool_cancel_reminder(
            store=store,
            reminder_id=str(args.get("reminder_id", "")),
        )

    def _handle_translate_text(args: dict[str, Any]) -> str:
        return translate_text(
            text=str(args.get("text", "")),
            target_language=str(args.get("target_language", "")),
            style=str(args.get("style", "natural")),
            groq_client=ai_client,
        )

    def _check_summarize_confirmation(args: dict[str, Any]) -> tuple[bool, str]:
        target, needs_confirm = resolve_summary_path(
            summaries_dir=config.summaries_dir,
            output_path=args.get("output_path"),
            filename=args.get("filename"),
        )
        action = "Overwrite existing file" if target.exists() else "Save summary to"
        return needs_confirm, f"{action} '{target}'?"

    def _handle_summarize_and_save(args: dict[str, Any]) -> str:
        return summarize_and_save(
            content=str(args.get("content", "")),
            summaries_dir=config.summaries_dir,
            output_path=args.get("output_path"),
            filename=args.get("filename"),
            style=str(args.get("style", "bullets")),
            groq_client=ai_client,
        )

    def _handle_create_sticky_note(args: dict[str, Any]) -> str:
        return tool_create_sticky_note(
            store=stickies,
            text=str(args.get("text", "")),
            color=str(args.get("color", "warm_yellow")),
            on_change=on_sticky_change,
        )

    def _handle_list_sticky_notes(args: dict[str, Any]) -> str:
        return tool_list_sticky_notes(
            store=stickies,
            visible_only=bool(args.get("visible_only", False)),
        )

    def _handle_toggle_sticky_notes(args: dict[str, Any]) -> str:
        return tool_toggle_sticky_notes(
            store=stickies,
            show=bool(args.get("show", True)),
            on_change=on_sticky_change,
        )

    def _handle_dismiss_sticky_note(args: dict[str, Any]) -> str:
        return tool_dismiss_sticky_note(
            store=stickies,
            sticky_id=str(args.get("sticky_id", "")),
            on_change=on_sticky_change,
        )

    def _handle_send_email(args: dict[str, Any]) -> str:
        to_address = validate_email_address(str(args.get("to_address", "")))
        return send_email(
            to_address=to_address,
            subject=str(args.get("subject", "")),
            body=str(args.get("body", "")),
            smtp_host=config.smtp_host,
            smtp_port=config.smtp_port,
            smtp_user=config.smtp_user,
            smtp_password=config.smtp_password,
            smtp_from=config.smtp_from,
        )

    registry.register(
        ToolDefinition(
            name="get_pet_status",
            description="Get Casper's current energy level (0-100), avatar state, and local time.",
            parameters={"type": "object", "properties": {}, "required": []},
            safety_level=SafetyLevel.DIRECT,
            handler=_handle_get_pet_status,
        )
    )
    registry.register(
        ToolDefinition(
            name="open_url",
            description="Open a safe http:// or https:// URL in the user's default web browser.",
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "The http or https URL to open."}
                },
                "required": ["url"],
            },
            safety_level=SafetyLevel.DIRECT,
            handler=_handle_open_url,
        )
    )
    registry.register(
        ToolDefinition(
            name="list_notes",
            description="List Casper's saved quick notes and tasks.",
            parameters={"type": "object", "properties": {}, "required": []},
            safety_level=SafetyLevel.DIRECT,
            handler=_handle_list_notes,
        )
    )
    registry.register(
        ToolDefinition(
            name="open_app",
            description=(
                "Open an allowlisted desktop application "
                f"({', '.join(config.allowed_apps)}). Requires user confirmation."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "app_name": {
                        "type": "string",
                        "description": f"Allowed app name: {', '.join(config.allowed_apps)}.",
                    }
                },
                "required": ["app_name"],
            },
            safety_level=SafetyLevel.CONFIRMATION_REQUIRED,
            handler=_handle_open_app,
        )
    )
    registry.register(
        ToolDefinition(
            name="add_note",
            description="Save a quick note or reminder to Casper's notes file. Requires user confirmation.",
            parameters={
                "type": "object",
                "properties": {
                    "note_text": {
                        "type": "string",
                        "description": "The note or task text to save.",
                    }
                },
                "required": ["note_text"],
            },
            safety_level=SafetyLevel.CONFIRMATION_REQUIRED,
            handler=_handle_add_note,
        )
    )
    registry.register(
        ToolDefinition(
            name="set_volume",
            description="Get or set system master volume (0-100) and/or mute/unmute audio.",
            parameters={
                "type": "object",
                "properties": {
                    "level": {
                        "type": "integer",
                        "description": "Volume level from 0 to 100. Omit to read current volume.",
                    },
                    "mute": {
                        "type": "boolean",
                        "description": "True to mute, False to unmute.",
                    },
                },
                "required": [],
            },
            safety_level=SafetyLevel.DIRECT,
            handler=_handle_set_volume,
        )
    )
    registry.register(
        ToolDefinition(
            name="set_brightness",
            description=(
                f"Get or set screen brightness ({config.min_brightness}-100%). "
                "Omit level to read current brightness."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "level": {
                        "type": "integer",
                        "description": f"Brightness percentage ({config.min_brightness} to 100).",
                    }
                },
                "required": [],
            },
            safety_level=SafetyLevel.DIRECT,
            handler=_handle_set_brightness,
        )
    )
    registry.register(
        ToolDefinition(
            name="send_whatsapp_message",
            description=(
                "Prepare and open WhatsApp to send a message to a phone number or contact. "
                "Requires user confirmation."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "recipient": {
                        "type": "string",
                        "description": "Phone number (e.g. +201001234567) or contact name.",
                    },
                    "message": {
                        "type": "string",
                        "description": "Message text to send.",
                    },
                },
                "required": ["recipient", "message"],
            },
            safety_level=SafetyLevel.CONFIRMATION_REQUIRED,
            handler=_handle_send_whatsapp,
        )
    )
    registry.register(
        ToolDefinition(
            name="send_email",
            description="Send an email to a recipient address. Requires user confirmation.",
            parameters={
                "type": "object",
                "properties": {
                    "to_address": {
                        "type": "string",
                        "description": "Recipient email address.",
                    },
                    "subject": {
                        "type": "string",
                        "description": "Email subject line.",
                    },
                    "body": {
                        "type": "string",
                        "description": "Email body text.",
                    },
                },
                "required": ["to_address", "subject", "body"],
            },
            safety_level=SafetyLevel.CONFIRMATION_REQUIRED,
            handler=_handle_send_email,
        )
    )
    registry.register(
        ToolDefinition(
            name="lookup_contact",
            description="Look up a saved contact's phone number by name or relationship alias (e.g. 'brother', 'أخويا').",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Name or relationship alias to search.",
                    }
                },
                "required": ["query"],
            },
            safety_level=SafetyLevel.DIRECT,
            handler=_handle_lookup_contact,
        )
    )
    registry.register(
        ToolDefinition(
            name="save_contact",
            description="Save a contact with a relationship alias, name, and phone number. Requires user confirmation.",
            parameters={
                "type": "object",
                "properties": {
                    "alias": {"type": "string", "description": "Relationship or nickname (e.g. 'brother', 'أخويا')."},
                    "name": {"type": "string", "description": "Contact's name."},
                    "phone": {"type": "string", "description": "Phone number with country code."},
                },
                "required": ["alias", "name", "phone"],
            },
            safety_level=SafetyLevel.CONFIRMATION_REQUIRED,
            handler=_handle_save_contact,
        )
    )
    registry.register(
        ToolDefinition(
            name="set_autostart",
            description="Enable or disable launching Casper automatically on Windows login. Requires user confirmation.",
            parameters={
                "type": "object",
                "properties": {
                    "enabled": {
                        "type": "boolean",
                        "description": "True to enable autostart, False to disable.",
                    }
                },
                "required": ["enabled"],
            },
            safety_level=SafetyLevel.CONFIRMATION_REQUIRED,
            handler=_handle_set_autostart,
        )
    )
    registry.register(
        ToolDefinition(
            name="add_reminder",
            description=(
                "Schedule a reminder. Supports ISO timestamps, HH:MM, or relative times "
                "like 'in 30 minutes' or 'بعد ساعة'."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "What to remind the user about."},
                    "remind_at": {
                        "type": "string",
                        "description": "ISO datetime, HH:MM, or relative time (e.g. 'in 30 minutes', 'بعد ساعة').",
                    },
                    "repeat": {
                        "type": "string",
                        "enum": ["none", "daily", "weekly"],
                        "description": "Optional repeat schedule (none, daily, weekly).",
                    },
                },
                "required": ["title", "remind_at"],
            },
            safety_level=SafetyLevel.DIRECT,
            handler=_handle_add_reminder,
        )
    )
    registry.register(
        ToolDefinition(
            name="list_reminders",
            description="List Casper's scheduled reminders.",
            parameters={
                "type": "object",
                "properties": {
                    "include_completed": {
                        "type": "boolean",
                        "description": "Whether to include completed reminders.",
                    }
                },
                "required": [],
            },
            safety_level=SafetyLevel.DIRECT,
            handler=_handle_list_reminders,
        )
    )
    registry.register(
        ToolDefinition(
            name="snooze_reminder",
            description="Snooze an existing reminder by its ID for a number of minutes (default 10).",
            parameters={
                "type": "object",
                "properties": {
                    "reminder_id": {"type": "string", "description": "Reminder ID."},
                    "minutes": {"type": "integer", "description": "Minutes to snooze (default 10)."},
                },
                "required": ["reminder_id"],
            },
            safety_level=SafetyLevel.DIRECT,
            handler=_handle_snooze_reminder,
        )
    )
    registry.register(
        ToolDefinition(
            name="cancel_reminder",
            description="Cancel a scheduled reminder by its ID.",
            parameters={
                "type": "object",
                "properties": {
                    "reminder_id": {"type": "string", "description": "Reminder ID."},
                },
                "required": ["reminder_id"],
            },
            safety_level=SafetyLevel.DIRECT,
            handler=_handle_cancel_reminder,
        )
    )
    registry.register(
        ToolDefinition(
            name="translate_text",
            description=(
                "Translate text into a target language using 'natural', 'academic', "
                "or 'technical' style."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Text to translate."},
                    "target_language": {
                        "type": "string",
                        "description": "Target language (e.g. 'Arabic', 'English', 'French').",
                    },
                    "style": {
                        "type": "string",
                        "enum": list(VALID_STYLES),
                        "description": "Translation style: natural, academic, or technical.",
                    },
                },
                "required": ["text", "target_language"],
            },
            safety_level=SafetyLevel.DIRECT,
            handler=_handle_translate_text,
        )
    )
    registry.register(
        ToolDefinition(
            name="summarize_and_save",
            description=(
                "Summarize text in its original language and save it to a .txt or .md file. "
                "Saves directly inside CASPER_SUMMARIES_DIR, or asks confirmation for custom/existing paths."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "content": {"type": "string", "description": "The text content to summarize."},
                    "output_path": {
                        "type": "string",
                        "description": "Optional custom .txt or .md destination path.",
                    },
                    "filename": {
                        "type": "string",
                        "description": "Optional filename inside the default summaries folder.",
                    },
                    "style": {
                        "type": "string",
                        "enum": list(VALID_SUMMARY_STYLES),
                        "description": "Summary style: bullets, paragraph, or concise.",
                    },
                },
                "required": ["content"],
            },
            safety_level=SafetyLevel.DIRECT,
            handler=_handle_summarize_and_save,
            confirmation_check=_check_summarize_confirmation,
        )
    )
    registry.register(
        ToolDefinition(
            name="create_sticky_note",
            description="Create and display a lightweight sticky note card on the desktop.",
            parameters={
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Sticky note text."},
                    "color": {
                        "type": "string",
                        "enum": list(VALID_STICKY_COLORS),
                        "description": "Note color theme.",
                    },
                },
                "required": ["text"],
            },
            safety_level=SafetyLevel.DIRECT,
            handler=_handle_create_sticky_note,
        )
    )
    registry.register(
        ToolDefinition(
            name="list_sticky_notes",
            description="List active desktop sticky notes.",
            parameters={
                "type": "object",
                "properties": {
                    "visible_only": {
                        "type": "boolean",
                        "description": "Only return currently visible stickies.",
                    }
                },
                "required": [],
            },
            safety_level=SafetyLevel.DIRECT,
            handler=_handle_list_sticky_notes,
        )
    )
    registry.register(
        ToolDefinition(
            name="toggle_sticky_notes",
            description="Show or hide desktop sticky notes.",
            parameters={
                "type": "object",
                "properties": {
                    "show": {
                        "type": "boolean",
                        "description": "True to show sticky notes, False to hide all.",
                    }
                },
                "required": ["show"],
            },
            safety_level=SafetyLevel.DIRECT,
            handler=_handle_toggle_sticky_notes,
        )
    )
    registry.register(
        ToolDefinition(
            name="dismiss_sticky_note",
            description="Dismiss/resolve a desktop sticky note by its ID.",
            parameters={
                "type": "object",
                "properties": {
                    "sticky_id": {"type": "string", "description": "Sticky note ID."},
                },
                "required": ["sticky_id"],
            },
            safety_level=SafetyLevel.DIRECT,
            handler=_handle_dismiss_sticky_note,
        )
    )
    return registry
