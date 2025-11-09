from dbm import sqlite3
from pathlib import Path

DB_PATH = Path("data.sqlite3")

def get_connection():
    # Создаёт файл, если его нет
    conn = sqlite3.connect(DB_PATH)
    # Включаем возврат результатов в виде словарей
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS integration_accounts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            company TEXT NOT NULL,
            email TEXT NOT NULL,
            api_key TEXT NOT NULL UNIQUE,
            active BOOLEAN NOT NULL DEFAULT 1,
            is_admin BOOLEAN NOT NULL DEFAULT 0
        )
    """)

    conn.commit()
    conn.close()


def add_integration_account(company: str, email: str, api_key: str, active: bool = True) -> None:
    """Добавляет новую интеграционную запись."""
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO integration_accounts (company, email, api_key, active) VALUES (?, ?, ?, ?)",
            (company, email, api_key, active),
        )
        conn.commit()


def get_account_by_api_key(api_key: str, active: bool = True) -> dict | None:
    """Возвращает запись по api_key и признаку активности."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM integration_accounts WHERE api_key = ? AND active = ?",
            (api_key, int(active)),
        ).fetchone()
        return dict(row) if row else None

