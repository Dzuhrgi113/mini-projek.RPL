import os
import sys
import unittest
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import db_store  # noqa: E402


class _FakeConnection:
    def __init__(self):
        self.closed = False
        self.commits = 0
        self.rollbacks = 0

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1

    def close(self):
        self.closed = True


class ConnectionLifecycleTests(unittest.TestCase):
    def test_connection_commits_and_closes(self):
        connection = _FakeConnection()
        with patch.object(db_store.sqlite3, "connect", return_value=connection):
            with db_store._conn() as opened:
                self.assertIs(opened, connection)

        self.assertEqual(connection.commits, 1)
        self.assertEqual(connection.rollbacks, 0)
        self.assertTrue(connection.closed)

    def test_connection_rolls_back_and_closes_after_error(self):
        connection = _FakeConnection()
        with patch.object(db_store.sqlite3, "connect", return_value=connection):
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                with db_store._conn():
                    raise RuntimeError("test failure")

        self.assertEqual(connection.commits, 0)
        self.assertEqual(connection.rollbacks, 1)
        self.assertTrue(connection.closed)


if __name__ == "__main__":
    unittest.main()
