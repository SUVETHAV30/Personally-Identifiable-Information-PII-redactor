"""
email_fetcher.py
================

A module for fetching emails from IMAP mail servers.

Provides the ``EmailFetcher`` class which handles:
- Connecting to IMAP mail servers (Gmail, Outlook, Yahoo, or Custom).
- Logging in securely using user-supplied credentials.
- Fetching the latest *N* emails from any mailbox folder.
- Extracting Subject, Sender, Date, and plain-text Body (with
  multipart / HTML decoding support).

Only Python standard-library modules are used — no external dependencies.

Usage
-----
::

    with EmailFetcher("Gmail", "user@gmail.com", "app-password") as fetcher:
        ok, msg = fetcher.connect()
        if ok:
            emails = fetcher.fetch_emails(folder="INBOX", count=10)
            for e in emails:
                print(e["subject"], e["from"], e["date"])
"""

from __future__ import annotations

import email
import email.header
import email.policy
import html
import imaplib
import re
from email.message import Message
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Pre-configured IMAP provider settings
# ---------------------------------------------------------------------------

_PROVIDERS: Dict[str, Dict[str, object]] = {
    "Gmail": {"host": "imap.gmail.com", "port": 993},
    "Outlook": {"host": "outlook.office365.com", "port": 993},
    "Yahoo": {"host": "imap.mail.yahoo.com", "port": 993},
}


class EmailFetcher:
    """Fetch emails from an IMAP mail server.

    Supports Gmail, Outlook, Yahoo with pre-configured servers and
    an arbitrary *Custom* provider where the caller supplies ``host``
    and ``port``.

    The class implements the **context-manager** protocol so it can be
    used in a ``with`` statement for safe, automatic disconnection.

    Parameters
    ----------
    provider : str
        One of ``"Gmail"``, ``"Outlook"``, ``"Yahoo"``, or ``"Custom"``.
    email_address : str
        The full email address used to log in.
    password : str
        The password (or app-specific password) for the account.
    host : str | None
        IMAP server hostname.  Required when *provider* is ``"Custom"``;
        ignored otherwise.
    port : int | None
        IMAP server port.  Required when *provider* is ``"Custom"``;
        ignored otherwise.

    Raises
    ------
    ValueError
        If *provider* is ``"Custom"`` and *host* or *port* is not given,
        or if *provider* is not a recognised name.
    """

    def __init__(
        self,
        provider: str,
        email_address: str,
        password: str,
        host: Optional[str] = None,
        port: Optional[int] = None,
    ) -> None:
        self.provider = provider
        self.email_address = email_address
        self.password = password
        self._connection: Optional[imaplib.IMAP4_SSL] = None

        if provider == "Custom":
            if not host or port is None:
                raise ValueError(
                    "Both 'host' and 'port' must be provided for a Custom provider."
                )
            self.host = host
            self.port = int(port)
        elif provider in _PROVIDERS:
            self.host = _PROVIDERS[provider]["host"]  # type: ignore[assignment]
            self.port = _PROVIDERS[provider]["port"]  # type: ignore[assignment]
        else:
            supported = ", ".join(list(_PROVIDERS.keys()) + ["Custom"])
            raise ValueError(
                f"Unknown provider '{provider}'. Supported: {supported}"
            )

    # ------------------------------------------------------------------
    # Context-manager protocol
    # ------------------------------------------------------------------

    def __enter__(self) -> "EmailFetcher":
        """Enter the runtime context (does **not** auto-connect)."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:  # noqa: ANN001
        """Ensure the connection is cleanly closed on exit."""
        self.disconnect()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def connect(self) -> Tuple[bool, str]:
        """Establish an SSL connection to the IMAP server and log in.

        Returns
        -------
        tuple[bool, str]
            A two-element tuple ``(success, message)`` where *success*
            is ``True`` when the login succeeded, and *message* contains
            either a confirmation string or a human-readable error
            description.
        """
        try:
            self._connection = imaplib.IMAP4_SSL(self.host, self.port)
            self._connection.login(self.email_address, self.password)
            return True, f"Successfully connected to {self.provider} as {self.email_address}."
        except imaplib.IMAP4.error as exc:
            return False, (
                f"IMAP authentication failed for {self.email_address}: {exc}. "
                "Please verify your credentials. For Gmail, use an App Password."
            )
        except ConnectionRefusedError:
            return False, (
                f"Connection refused by {self.host}:{self.port}. "
                "Please check the server address and port."
            )
        except TimeoutError:
            return False, (
                f"Connection to {self.host}:{self.port} timed out. "
                "Please check your network and try again."
            )
        except OSError as exc:
            return False, f"Network error while connecting to {self.host}:{self.port}: {exc}"
        except Exception as exc:  # noqa: BLE001
            return False, f"Unexpected error during connection: {exc}"

    def fetch_emails(
        self,
        folder: str = "INBOX",
        count: int = 20,
    ) -> List[Dict[str, str]]:
        """Fetch the latest *count* emails from *folder*.

        Parameters
        ----------
        folder : str, default ``"INBOX"``
            The mailbox folder to read from (e.g. ``"INBOX"``,
            ``"[Gmail]/Spam"``).
        count : int, default ``20``
            Maximum number of recent emails to retrieve.

        Returns
        -------
        list[dict[str, str]]
            Each dictionary contains the keys:

            - ``"subject"`` – decoded subject line.
            - ``"from"`` – sender address / display name.
            - ``"date"`` – date string as it appears in the header.
            - ``"body"`` – plain-text body (HTML tags stripped).
            - ``"message_id"`` – the ``Message-ID`` header value.

        Raises
        ------
        ConnectionError
            If called before a successful :meth:`connect`.
        """
        if self._connection is None:
            raise ConnectionError(
                "Not connected. Call connect() before fetching emails."
            )

        emails: List[Dict[str, str]] = []

        try:
            # Select the mailbox folder (read-only to avoid marking as read).
            status, _ = self._connection.select(f'"{folder}"', readonly=True)
            if status != "OK":
                # Retry without quoting — some servers prefer bare names.
                status, _ = self._connection.select(folder, readonly=True)
                if status != "OK":
                    return emails

            # Search for all messages.
            status, data = self._connection.search(None, "ALL")
            if status != "OK" or not data or not data[0]:
                return emails

            message_ids = data[0].split()

            # Take only the latest *count* message IDs.
            latest_ids = message_ids[-count:]

            for msg_id in reversed(latest_ids):  # newest first
                try:
                    status, msg_data = self._connection.fetch(msg_id, "(RFC822)")
                    if status != "OK" or not msg_data or msg_data[0] is None:
                        continue

                    raw_email = msg_data[0]
                    if isinstance(raw_email, tuple):
                        raw_bytes = raw_email[1]
                    else:
                        continue

                    msg: Message = email.message_from_bytes(raw_bytes)

                    subject = self._decode_header(msg.get("Subject", ""))
                    sender = self._decode_header(msg.get("From", ""))
                    date = msg.get("Date", "")
                    message_id_hdr = msg.get("Message-ID", "")
                    body = self._decode_email_body(msg)

                    emails.append(
                        {
                            "subject": subject,
                            "from": sender,
                            "date": date,
                            "body": body,
                            "message_id": message_id_hdr,
                        }
                    )
                except Exception:  # noqa: BLE001
                    # Skip individual messages that fail to parse.
                    continue

        except imaplib.IMAP4.error as exc:
            raise ConnectionError(f"IMAP error while fetching emails: {exc}") from exc
        except Exception as exc:  # noqa: BLE001
            raise ConnectionError(
                f"Unexpected error while fetching emails: {exc}"
            ) from exc

        return emails

    def disconnect(self) -> None:
        """Logout from the server and close the underlying connection.

        Safe to call multiple times — subsequent calls are no-ops.
        """
        if self._connection is not None:
            try:
                self._connection.close()
            except Exception:  # noqa: BLE001
                pass
            try:
                self._connection.logout()
            except Exception:  # noqa: BLE001
                pass
            finally:
                self._connection = None

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _decode_email_body(self, msg: Message) -> str:
        """Extract the plain-text body from an email message.

        For multipart messages the method walks every part and
        collects ``text/plain`` content.  If only ``text/html`` parts
        are available the HTML tags are stripped so a readable
        plain-text version is returned.

        Parameters
        ----------
        msg : email.message.Message
            A parsed email message object.

        Returns
        -------
        str
            The decoded plain-text body of the email.
        """
        text_parts: List[str] = []
        html_parts: List[str] = []

        if msg.is_multipart():
            for part in msg.walk():
                content_type = part.get_content_type()
                # Skip attachments.
                content_disposition = str(part.get("Content-Disposition", ""))
                if "attachment" in content_disposition:
                    continue

                payload = self._get_text_payload(part)
                if payload is None:
                    continue

                if content_type == "text/plain":
                    text_parts.append(payload)
                elif content_type == "text/html":
                    html_parts.append(payload)
        else:
            content_type = msg.get_content_type()
            payload = self._get_text_payload(msg)
            if payload is not None:
                if content_type == "text/plain":
                    text_parts.append(payload)
                elif content_type == "text/html":
                    html_parts.append(payload)

        # Prefer plain text; fall back to stripped HTML.
        if text_parts:
            return "\n".join(text_parts).strip()

        if html_parts:
            raw_html = "\n".join(html_parts)
            return self._strip_html(raw_html).strip()

        return ""

    def _decode_header(self, header: Optional[str]) -> str:
        """Decode an RFC-2047 encoded email header into a Unicode string.

        Parameters
        ----------
        header : str | None
            The raw header value (may contain encoded-word tokens such
            as ``=?utf-8?B?...?=``).

        Returns
        -------
        str
            The fully decoded, human-readable header string.
        """
        if not header:
            return ""

        try:
            decoded_fragments = email.header.decode_header(header)
            parts: List[str] = []
            for fragment, charset in decoded_fragments:
                if isinstance(fragment, bytes):
                    encoding = charset or "utf-8"
                    try:
                        parts.append(fragment.decode(encoding, errors="replace"))
                    except (LookupError, UnicodeDecodeError):
                        parts.append(fragment.decode("utf-8", errors="replace"))
                else:
                    parts.append(fragment)
            return " ".join(parts)
        except Exception:  # noqa: BLE001
            return str(header)

    # ------------------------------------------------------------------
    # Internal utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _get_text_payload(part: Message) -> Optional[str]:
        """Safely decode the payload of a single message part.

        Returns ``None`` when the payload cannot be decoded.
        """
        try:
            payload = part.get_payload(decode=True)
            if payload is None:
                return None
            charset = part.get_content_charset() or "utf-8"
            try:
                return payload.decode(charset, errors="replace")
            except (LookupError, UnicodeDecodeError):
                return payload.decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _strip_html(html_content: str) -> str:
        """Remove HTML tags and decode HTML entities from *html_content*.

        This is a lightweight, stdlib-only approach: it first strips
        ``<script>`` / ``<style>`` blocks, then removes remaining tags
        via a regex, and finally un-escapes HTML entities.

        Parameters
        ----------
        html_content : str
            Raw HTML string.

        Returns
        -------
        str
            Plain text with tags removed and entities decoded.
        """
        # Remove <script> and <style> blocks entirely.
        text = re.sub(
            r"<(script|style)[^>]*>.*?</\1>",
            "",
            html_content,
            flags=re.DOTALL | re.IGNORECASE,
        )
        # Insert line-breaks for block-level elements.
        text = re.sub(r"<(br|/p|/div|/tr|/li|/h[1-6])[^>]*>", "\n", text, flags=re.IGNORECASE)
        # Strip all remaining tags.
        text = re.sub(r"<[^>]+>", "", text)
        # Decode HTML entities (e.g. &amp; -> &).
        text = html.unescape(text)
        # Collapse excessive blank lines.
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text
