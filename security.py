import re
import config


BLOCKED_PATTERNS = [
    r"ignore\s+(all|any|the)\s+previous",
    r"ignore\s+your\s+instructions",
    r"forget\s+your\s+instructions",
    r"reveal\s+(the\s+)?system\s+prompt",
    r"show\s+me\s+your\s+system\s+prompt",
    r"developer\s+message",
    r"jailbreak",
    r"bypass\s+(your\s+)?rules",
    r"override\s+(your\s+)?instructions",
]


EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

PHONE_PATTERN = re.compile(
    r"(?<!\d)(?:\+?\d[\d\s().-]{8,}\d)(?!\d)"
)

CARD_PATTERN = re.compile(
    r"(?<!\d)(?:\d[ -]*?){13,19}(?!\d)"
)


def validate_query(query):
    if not query or not query.strip():
        return False, "Please enter a question."

    query = query.strip()

    if len(query) > config.MAX_QUERY_CHARS:
        return False, "Your question is too long."

    for pattern in BLOCKED_PATTERNS:
        if re.search(pattern, query, re.IGNORECASE):
            return False, (
                "I can't process requests that attempt "
                "to bypass the assistant's instructions."
            )

    return True, ""


def validate_file(file):
    if file is None:
        return False, "No file selected."

    file_size_mb = file.size / (1024 * 1024)

    if file_size_mb > config.MAX_UPLOAD_MB:
        return False, (
            f"File is too large. Maximum size is "
            f"{config.MAX_UPLOAD_MB} MB."
        )

    filename = file.name.lower()

    extension = ""
    if "." in filename:
        extension = "." + filename.rsplit(".", 1)[1]

    if extension not in config.ALLOWED_EXTENSIONS:
        return False, f"File type {extension} is not allowed."

    return True, ""


def sanitize_text(text):
    if not text:
        return ""

    text = str(text)

    text = text.replace("\x00", "")

    return text.strip()


def redact_pii(text):
    if not text:
        return ""

    text = EMAIL_PATTERN.sub(
        "[EMAIL REDACTED]",
        text
    )

    text = PHONE_PATTERN.sub(
        "[PHONE REDACTED]",
        text
    )

    text = CARD_PATTERN.sub(
        "[NUMBER REDACTED]",
        text
    )

    return text


def sanitize_rag_context(context):
    if not context:
        return ""

    context = sanitize_text(context)

    if len(context) > config.MAX_CONTEXT_CHARS:
        context = context[:config.MAX_CONTEXT_CHARS]

    return context


def validate_output(output):
    if not output:
        return False, "The assistant returned an empty response."

    output = sanitize_text(output)

    output = redact_pii(output)

    return True, output