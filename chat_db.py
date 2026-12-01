import sqlite3
import datetime
import config


def get_conn():

    conn = sqlite3.connect(
        config.DB_FILE,
        check_same_thread=False
    )

    conn.execute(
        "PRAGMA foreign_keys = ON"
    )

    conn.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (session_id)
            REFERENCES sessions(id)
        )
    """)

    conn.commit()

    return conn


def create_session(title="New chat"):

    conn = get_conn()

    now = datetime.datetime.now().isoformat()

    cur = conn.execute(
        """
        INSERT INTO sessions
        (title, created_at)
        VALUES (?, ?)
        """,
        (title, now),
    )

    conn.commit()

    session_id = cur.lastrowid

    conn.close()

    return session_id


def rename_session(session_id, title):

    conn = get_conn()

    conn.execute(
        """
        UPDATE sessions
        SET title = ?
        WHERE id = ?
        """,
        (
            title[:60],
            session_id,
        ),
    )

    conn.commit()
    conn.close()


def get_all_sessions():

    conn = get_conn()

    rows = conn.execute(
        """
        SELECT id, title, created_at
        FROM sessions
        ORDER BY id DESC
        """
    ).fetchall()

    conn.close()

    return rows


def add_message(
    session_id,
    role,
    content,
):

    conn = get_conn()

    now = datetime.datetime.now().isoformat()

    cur = conn.execute(
        """
        INSERT INTO messages
        (session_id, role, content, created_at)
        VALUES (?, ?, ?, ?)
        """,
        (
            session_id,
            role,
            content,
            now,
        ),
    )

    conn.commit()

    message_id = cur.lastrowid

    conn.close()

    return message_id


def get_messages(session_id):

    conn = get_conn()

    rows = conn.execute(
        """
        SELECT id, role, content
        FROM messages
        WHERE session_id = ?
        ORDER BY id ASC
        """,
        (session_id,),
    ).fetchall()

    conn.close()

    return rows


def get_simple_messages(session_id):

    return [
        (role, content)
        for _, role, content
        in get_messages(session_id)
    ]


def delete_message(message_id):

    conn = get_conn()

    conn.execute(
        """
        DELETE FROM messages
        WHERE id = ?
        """,
        (message_id,),
    )

    conn.commit()
    conn.close()


def delete_messages_after(
    message_id,
    session_id,
):

    conn = get_conn()

    conn.execute(
        """
        DELETE FROM messages
        WHERE session_id = ?
        AND id >= ?
        """,
        (
            session_id,
            message_id,
        ),
    )

    conn.commit()
    conn.close()


def delete_session(session_id):

    conn = get_conn()

    # Delete child records first
    conn.execute(
        """
        DELETE FROM messages
        WHERE session_id = ?
        """,
        (session_id,),
    )

    # Delete parent record
    conn.execute(
        """
        DELETE FROM sessions
        WHERE id = ?
        """,
        (session_id,),
    )

    conn.commit()

    conn.close()


def clear_all_sessions():

    conn = get_conn()

    conn.execute(
        "DELETE FROM messages"
    )

    conn.execute(
        "DELETE FROM sessions"
    )

    conn.commit()

    conn.close()