import sqlite3
from pathlib import Path

DB_PATH = Path("data/users.db")


class UserDatabase:
    def __init__(self, db_path=DB_PATH):
        self.db_path = db_path
        self.conn = sqlite3.connect(self.db_path)
        self._create_table()

    def _create_table(self):
        cursor = self.conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                name TEXT,
                role TEXT,
                access_level TEXT
            )
            """
        )
        self.conn.commit()

    def add_user(self, user_id: str, name: str, role: str, access_level: str):
        cursor = self.conn.cursor()
        cursor.execute(
            """
            INSERT OR REPLACE INTO users (user_id, name, role, access_level)
            VALUES (?, ?, ?, ?)
            """,
            (user_id, name, role, access_level),
        )
        self.conn.commit()

    def get_user(self, user_id: str):
        cursor = self.conn.cursor()
        cursor.execute(
            "SELECT user_id, name, role, access_level FROM users WHERE user_id=?",
            (user_id,),
        )
        row = cursor.fetchone()

        if row is None:
            return None

        return {
            "user_id": row[0],
            "name": row[1],
            "role": row[2],
            "access_level": row[3],
        }
