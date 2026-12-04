import json
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from chainlit.context import context
from chainlit.logger import logger

if TYPE_CHECKING:
    from chainlit.message import Message

chat_contexts: Dict[str, List["Message"]] = {}

# Metadata key under which the model-only attachment snippet is frozen when a
# message enters the chat context. Metadata is part of the persisted step, so
# the snippet survives a thread reload even when reloaded elements only carry
# objectKey references. The Element.to_dict() contract is intentionally
# untouched: this lives on the message metadata, not on the element dict.
ATTACHMENT_CONTEXT_METADATA_KEY = "element_context"

# Keys accepted when reading a frozen snippet (canonical key first, followed by
# descriptive aliases in case the snippet was produced by another version).
_ATTACHMENT_CONTEXT_METADATA_KEYS = (
    ATTACHMENT_CONTEXT_METADATA_KEY,
    "attachments_context",
    "attachment_context",
    "context_text",
)


def coerce_message_metadata(metadata: Any) -> Dict[str, Any]:
    """Normalize message metadata (dict, JSON string from the data layer)."""
    if isinstance(metadata, dict):
        return metadata
    if isinstance(metadata, str) and metadata.strip():
        try:
            parsed = json.loads(metadata)
        except (json.JSONDecodeError, ValueError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def collect_elements_context(message: "Message") -> Optional[str]:
    """Build the model-only attachment block from a message's live elements."""
    elements = getattr(message, "elements", None)
    if not isinstance(elements, list):
        return None

    blocks: List[str] = []
    for element in elements:
        to_context_text = getattr(element, "to_context_text", None)
        if not callable(to_context_text):
            continue
        try:
            block = to_context_text()
        except Exception as exc:  # context assembly must never break
            logger.debug("Failed to render element context: %s", exc)
            block = None
        if isinstance(block, str) and block.strip():
            blocks.append(block.strip())

    return "\n\n".join(blocks) if blocks else None


def get_frozen_attachment_context(message: "Message") -> Optional[str]:
    """Return the attachment snippet frozen in the message metadata, if any."""
    metadata = coerce_message_metadata(getattr(message, "metadata", None))
    for key in _ATTACHMENT_CONTEXT_METADATA_KEYS:
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def freeze_message_context(message: "Message") -> Optional[str]:
    """Freeze the attachment snippet into ``message.metadata`` at add time.

    Live elements are rendered through their model-only text outlet and the
    result is stored under :data:`ATTACHMENT_CONTEXT_METADATA_KEY`. Because
    ``Message.to_dict()`` includes metadata, the snippet is persisted with the
    step and remains available after refresh/resume.
    """
    raw_metadata = getattr(message, "metadata", None)
    metadata = coerce_message_metadata(raw_metadata)

    live_block = collect_elements_context(message)
    if live_block:
        metadata[ATTACHMENT_CONTEXT_METADATA_KEY] = live_block
    elif ATTACHMENT_CONTEXT_METADATA_KEY not in metadata:
        frozen = get_frozen_attachment_context(message)
        if frozen:
            metadata[ATTACHMENT_CONTEXT_METADATA_KEY] = frozen

    # Normalize None / JSON-string metadata back to a dict on the message.
    if raw_metadata is not metadata:
        try:
            message.metadata = metadata
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("Could not freeze message context metadata: %s", exc)

    frozen = metadata.get(ATTACHMENT_CONTEXT_METADATA_KEY)
    return frozen if isinstance(frozen, str) else None


def get_message_context_content(message: "Message") -> str:
    """Compose the model-facing content of one message.

    The original ``content`` is preserved verbatim; attachment text (from the
    frozen metadata snippet or from live elements) is appended so the model
    can actually read CSV rows and know about images/PDFs.
    """
    content = getattr(message, "content", "")
    if content is None:
        content = ""
    elif not isinstance(content, str):
        content = str(content)

    attachment_block = get_frozen_attachment_context(
        message
    ) or collect_elements_context(message)
    if attachment_block and attachment_block.strip():
        attachment_block = attachment_block.strip()
        if content.strip():
            return f"{content.rstrip()}\n\n{attachment_block}"
        return attachment_block

    return content


def trim_context_by_groups(
    messages: List[Dict[str, str]],
    max_tokens: Optional[int] = None,
    max_chars: Optional[int] = None,
    max_groups: Optional[int] = None,
) -> List[Dict[str, str]]:
    """Trim OpenAI-style messages while keeping question/answer groups intact.

    A group starts at a ``user`` message (the question together with its
    attachment snippet) and includes every following message until the next
    ``user`` message. Groups are evicted oldest-first as atomic units, so a
    retained assistant answer is never left without its originating question
    (which would make the model invent context). Leading non-user messages
    (e.g. a system prompt) are pinned.
    """
    if not messages:
        return []

    budget_chars = max_chars
    if budget_chars is None and max_tokens is not None:
        # Rough estimate (~4 chars per token for mixed CJK/Latin text), used
        # only to decide how many whole groups fit the window.
        budget_chars = max(1, max_tokens * 4)

    if max_groups is None and budget_chars is None:
        return list(messages)

    prefix: List[Dict[str, str]] = []
    groups: List[List[Dict[str, str]]] = []
    current_group: Optional[List[Dict[str, str]]] = None

    for message in messages:
        if message.get("role") == "user":
            current_group = [message]
            groups.append(current_group)
        elif current_group is None:
            prefix.append(message)
        else:
            current_group.append(message)

    if max_groups is not None:
        groups = groups[-max_groups:]

    if budget_chars is not None:

        def total_chars() -> int:
            return sum(len(item.get("content") or "") for item in prefix) + sum(
                len(item.get("content") or "") for group in groups for item in group
            )

        while len(groups) > 1 and total_chars() > budget_chars:
            groups.pop(0)

    trimmed = list(prefix)
    for group in groups:
        trimmed.extend(group)
    return trimmed


class ChatContext:
    def get(self) -> List["Message"]:
        if not context.session:
            return []

        if context.session.id not in chat_contexts:
            # Create a new chat context
            chat_contexts[context.session.id] = []

        return chat_contexts[context.session.id].copy()

    def add(self, message: "Message"):
        if not context.session:
            return

        if context.session.id not in chat_contexts:
            chat_contexts[context.session.id] = []

        if message not in chat_contexts[context.session.id]:
            chat_contexts[context.session.id].append(message)

        freeze_message_context(message)

        return message

    def remove(self, message: "Message") -> bool:
        if not context.session:
            return False

        if context.session.id not in chat_contexts:
            return False

        if message in chat_contexts[context.session.id]:
            chat_contexts[context.session.id].remove(message)
            return True

        return False

    def clear(self) -> None:
        if context.session and context.session.id in chat_contexts:
            chat_contexts[context.session.id] = []

    def to_openai(
        self,
        max_tokens: Optional[int] = None,
        max_chars: Optional[int] = None,
        max_groups: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        """Return the conversation in OpenAI chat format.

        Attachment context is appended to user messages. When a window budget
        (``max_tokens``/``max_chars``) or ``max_groups`` is provided, history
        is trimmed by whole question/answer groups instead of by message count.
        """
        messages = []
        for message in self.get():
            if message.type == "assistant_message":
                role = "assistant"
            elif message.type == "user_message":
                role = "user"
            else:
                role = "system"
            messages.append(
                {"role": role, "content": get_message_context_content(message)}
            )

        return trim_context_by_groups(
            messages,
            max_tokens=max_tokens,
            max_chars=max_chars,
            max_groups=max_groups,
        )


chat_context = ChatContext()
