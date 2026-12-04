"""Confirmation-required WhatsApp, contacts, and Email messaging tools for Casper."""

from __future__ import annotations

import difflib
import json
import os
import re
import smtplib
import webbrowser
from collections.abc import Callable
from email.message import EmailMessage
from pathlib import Path
from typing import Any
from urllib.parse import quote

from app.tools.guardrails import GuardrailError

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
_NON_DIGIT_RE = re.compile(r"[^\d]")


def validate_email_address(address: str) -> str:
    """Validate basic email address syntax."""
    cleaned = (address or "").strip()
    if not _EMAIL_RE.match(cleaned):
        raise GuardrailError(f"Invalid email address: {address!r}.")
    return cleaned


def load_contacts(contacts_file: Path) -> list[dict[str, Any]]:
    """Load saved contacts from a JSON file."""
    if not contacts_file.exists():
        return []
    try:
        data = json.loads(contacts_file.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)]
    except (OSError, json.JSONDecodeError):
        return []
    return []


def save_contact(
    alias: str,
    name: str,
    phone: str,
    contacts_file: Path,
) -> str:
    """Save or update a contact with alias/relationship label and phone number."""
    cleaned_name = (name or "").strip()
    cleaned_alias = (alias or "").strip()
    cleaned_phone = (phone or "").strip()
    digits = _NON_DIGIT_RE.sub("", cleaned_phone)

    if not cleaned_name:
        raise GuardrailError("Contact name cannot be empty.")
    if len(digits) < 7:
        raise GuardrailError("Contact phone number must contain at least 7 digits.")

    normalized_phone = f"+{digits}" if cleaned_phone.startswith("+") else digits
    aliases = []
    for item in (cleaned_alias, cleaned_name):
        if item and item not in aliases:
            aliases.append(item)

    contacts = load_contacts(contacts_file)
    for entry in contacts:
        existing_digits = _NON_DIGIT_RE.sub("", str(entry.get("phone", "")))
        if (
            str(entry.get("name", "")).strip().lower() == cleaned_name.lower()
            or existing_digits == digits
        ):
            entry["name"] = cleaned_name
            entry["phone"] = normalized_phone
            if cleaned_alias:
                entry["alias"] = cleaned_alias
            existing_aliases = list(entry.get("aliases", []))
            for a in aliases:
                if a not in existing_aliases:
                    existing_aliases.append(a)
            entry["aliases"] = existing_aliases
            contacts_file.parent.mkdir(parents=True, exist_ok=True)
            contacts_file.write_text(
                json.dumps(contacts, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            return f"Updated contact '{cleaned_name}' ({normalized_phone})."

    contacts.append(
        {
            "name": cleaned_name,
            "alias": cleaned_alias or cleaned_name,
            "aliases": aliases,
            "phone": normalized_phone,
        }
    )
    contacts_file.parent.mkdir(parents=True, exist_ok=True)
    contacts_file.write_text(
        json.dumps(contacts, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return f"Saved contact '{cleaned_name}' (alias: '{cleaned_alias or cleaned_name}', phone: {normalized_phone})."


def lookup_contact(query: str, contacts_file: Path) -> list[dict[str, Any]]:
    """Find matching contacts by name or relationship alias (case-insensitive + fuzzy)."""
    cleaned = (query or "").strip().lower()
    if not cleaned:
        return []

    contacts = load_contacts(contacts_file)
    exact: list[dict[str, Any]] = []
    partial: list[dict[str, Any]] = []
    search_pool: list[tuple[str, dict[str, Any]]] = []

    for entry in contacts:
        keys = [
            str(entry.get("name", "")).strip(),
            str(entry.get("alias", "")).strip(),
            *(str(a).strip() for a in entry.get("aliases", [])),
        ]
        lower_keys = [k.lower() for k in keys if k]
        if cleaned in lower_keys:
            exact.append(entry)
            continue
        if any(cleaned in k or k in cleaned for k in lower_keys):
            partial.append(entry)
            continue
        for k in lower_keys:
            search_pool.append((k, entry))

    if exact:
        return exact
    if partial:
        return partial

    close_keys = difflib.get_close_matches(
        cleaned, [k for k, _ in search_pool], n=3, cutoff=0.6
    )
    fuzzy: list[dict[str, Any]] = []
    for ck in close_keys:
        for k, entry in search_pool:
            if k == ck and entry not in fuzzy:
                fuzzy.append(entry)
    return fuzzy


def format_whatsapp_target(recipient: str) -> tuple[str, bool]:
    """Normalize recipient into (digits_or_name, is_phone_number)."""
    cleaned = (recipient or "").strip()
    if not cleaned:
        raise GuardrailError("WhatsApp recipient cannot be empty.")

    digits = _NON_DIGIT_RE.sub("", cleaned)
    if digits and len(digits) >= 7 and not any(ch.isalpha() for ch in cleaned):
        return digits, True
    return cleaned, False


def resolve_whatsapp_recipient(
    recipient: str,
    contacts_file: Path | None = None,
) -> tuple[str | None, str]:
    """Resolve recipient to (phone_digits_or_None, display_label)."""
    target, is_phone = format_whatsapp_target(recipient)
    if is_phone:
        return target, recipient.strip()

    if contacts_file is not None:
        matches = lookup_contact(target, contacts_file)
        if matches:
            best = matches[0]
            phone_digits = _NON_DIGIT_RE.sub("", str(best.get("phone", "")))
            if len(phone_digits) >= 7:
                name = str(best.get("name", target))
                return phone_digits, f"{name} ({best.get('phone', phone_digits)})"

    return None, recipient.strip()


def build_whatsapp_send_uri(recipient: str, message: str) -> tuple[str, str]:
    """Build safe (whatsapp_uri, wa_me_url) for sending a WhatsApp message."""
    target, is_phone = format_whatsapp_target(recipient)
    cleaned_msg = (message or "").strip()
    if not cleaned_msg:
        raise GuardrailError("WhatsApp message cannot be empty.")

    encoded_msg = quote(cleaned_msg)
    if is_phone:
        return (
            f"whatsapp://send?phone={target}&text={encoded_msg}",
            f"https://wa.me/{target}?text={encoded_msg}",
        )
    return (
        f"whatsapp://send?text={encoded_msg}",
        f"https://wa.me/?text={encoded_msg}",
    )


def send_whatsapp_message(
    recipient: str,
    message: str,
    *,
    contacts_file: Path | None = None,
    uri_opener: Callable[[str], None] | None = None,
    web_opener: Callable[[str], bool] = webbrowser.open,
) -> str:
    """Resolve contact if needed and open WhatsApp with a pre-filled message (no shell)."""
    cleaned_msg = (message or "").strip()
    if not cleaned_msg:
        raise GuardrailError("WhatsApp message cannot be empty.")

    resolved_digits, label = resolve_whatsapp_recipient(recipient, contacts_file=contacts_file)
    if resolved_digits is None:
        return (
            f"I couldn't find '{recipient.strip()}' in your contacts. "
            "What is their phone number (with country code)? "
            "You can also ask me to save them for next time!"
        )

    whatsapp_uri, wa_me_url = build_whatsapp_send_uri(resolved_digits, cleaned_msg)
    start_uri = uri_opener if uri_opener is not None else getattr(os, "startfile", None)

    if start_uri is not None:
        try:
            start_uri(whatsapp_uri)
            return f"Opened WhatsApp with your message for {label}."
        except OSError:
            pass

    if web_opener(wa_me_url):
        return f"Opened WhatsApp Web link with your message for {label}."
    return "Could not open WhatsApp or WhatsApp Web on this PC."


def send_email(
    to_address: str,
    subject: str,
    body: str,
    *,
    smtp_host: str = "",
    smtp_port: int = 587,
    smtp_user: str = "",
    smtp_password: str = "",
    smtp_from: str = "",
    smtp_factory: Any = smtplib.SMTP,
) -> str:
    """Send an email via configured SMTP settings, or report missing env vars cleanly."""
    recipient = validate_email_address(to_address)
    cleaned_subject = (subject or "").strip()
    cleaned_body = (body or "").strip()
    if not cleaned_subject:
        raise GuardrailError("Email subject cannot be empty.")
    if not cleaned_body:
        raise GuardrailError("Email body cannot be empty.")

    missing = [
        name
        for name, val in (
            ("CASPER_SMTP_HOST", smtp_host),
            ("CASPER_SMTP_USER", smtp_user),
            ("CASPER_SMTP_PASSWORD", smtp_password),
        )
        if not val.strip()
    ]
    if missing:
        return (
            "Email is not configured yet. Please set these in your .env file: "
            + ", ".join(missing)
            + "."
        )

    sender = (smtp_from or smtp_user).strip()
    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = recipient
    msg["Subject"] = cleaned_subject
    msg.set_content(cleaned_body)

    try:
        with smtp_factory(smtp_host.strip(), int(smtp_port), timeout=15) as server:
            server.starttls()
            server.login(smtp_user.strip(), smtp_password)
            server.send_message(msg)
        return f"Sent email to {recipient} (Subject: {cleaned_subject})."
    except Exception as exc:
        return f"Could not send email right now ({exc})."
