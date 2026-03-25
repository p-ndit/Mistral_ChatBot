import hashlib
from database import (
    save_session, get_session_by_hash,
    get_all_sessions, session_exists
)

def get_file_hash(file_bytes: bytes) -> str:
    """Generate short MD5 hash from file content."""
    return hashlib.md5(file_bytes).hexdigest()[:12]

def build_session_id(filename: str, file_hash: str) -> str:
    """Build a unique session ID from filename + hash."""
    clean_name = filename.replace(" ", "_").replace(".", "_")
    return f"{clean_name}_{file_hash}"

def check_duplicate(file_bytes: bytes, filename: str) -> dict:
    """
    Check if this document was already uploaded before.
    Returns: { "is_duplicate": bool, "session_id": str or None }
    """
    file_hash = get_file_hash(file_bytes)
    existing = get_session_by_hash(file_hash)
    if existing:
        return {
            "is_duplicate": True,
            "session_id": existing["session_id"],
            "filename": existing["filename"],
            "uploaded_at": existing.get("uploaded_at", "")
        }
    return {"is_duplicate": False, "session_id": None}

def register_session(file_bytes: bytes, filename: str) -> str:
    """
    Register a new document session.
    Returns the new session_id.
    """
    file_hash = get_file_hash(file_bytes)
    session_id = build_session_id(filename, file_hash)
    save_session(session_id, filename, file_hash)
    print(f"  🆔 New session created: {session_id}")
    return session_id

def get_session_list() -> list[dict]:
    """Return all registered document sessions."""
    return get_all_sessions()
