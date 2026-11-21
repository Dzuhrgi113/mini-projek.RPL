import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import auth_manager


class PasswordResetSafetyTests(unittest.TestCase):
    def test_missing_user_file_does_not_create_default_accounts(self):
        with tempfile.TemporaryDirectory() as directory:
            users_file = os.path.join(directory, "users.json")
            with patch.object(auth_manager, "DATA_DIR", directory), \
                 patch.object(auth_manager, "USERS_FILE", users_file):
                users = auth_manager.init_users_db()
            self.assertEqual(users, {})
            self.assertFalse(os.path.exists(users_file))

    def test_rate_limit_is_three_per_hour(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(auth_manager, "RESET_LIMIT_DB",
                              os.path.join(directory, "limits.db")):
                results = [
                    auth_manager._allow_password_reset_request(
                        "person@example.test", now=1_000 + i)
                    for i in range(4)
                ]
        self.assertEqual(results, [True, True, True, False])

    def test_request_result_never_contains_token_or_url(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(auth_manager, "RESET_LIMIT_DB",
                              os.path.join(directory, "limits.db")), \
                 patch.object(auth_manager, "get_user_by_email",
                              return_value={"name": "Patient"}), \
                 patch.object(auth_manager, "create_password_reset_token",
                              return_value="secret-token"), \
                 patch.object(auth_manager, "get_app_base_url",
                              return_value="https://example.test"), \
                 patch.object(auth_manager, "send_password_reset_email",
                              return_value={"success": True, "status": "SENT"}):
                result = auth_manager.request_password_reset("person@example.test")
        self.assertEqual(result, {"status": "REQUEST_ACCEPTED"})
        self.assertNotIn("secret-token", str(result))
        self.assertNotIn("reset_url", result)

    def test_failed_delivery_keeps_response_generic_and_removes_token(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(auth_manager, "RESET_LIMIT_DB", os.path.join(directory, "limits.db")), \
                 patch.object(auth_manager, "get_user_by_email", return_value={"name": "Patient"}), \
                 patch.object(auth_manager, "create_password_reset_token", return_value="secret-token"), \
                 patch.object(auth_manager, "_delete_password_reset_token") as remove_token, \
                 patch.object(auth_manager, "send_password_reset_email",
                              return_value={"success": False, "status": "SMTP_ERROR"}):
                result = auth_manager.request_password_reset("person@example.test")
        self.assertEqual(result, {"status": "REQUEST_ACCEPTED"})
        remove_token.assert_called_once_with("secret-token")

    def test_google_account_is_created_without_storing_oauth_tokens(self):
        with tempfile.TemporaryDirectory() as directory:
            users_file = os.path.join(directory, "users.json")
            with patch.object(auth_manager, "DATA_DIR", directory), \
                 patch.object(auth_manager, "USERS_FILE", users_file):
                user, error = auth_manager.get_or_create_google_user({
                    "id": "google-subject", "email": "person@example.test",
                    "name": "Patient", "picture": "https://example.test/avatar.png",
                    "access_token": "must-not-be-stored",
                })
                stored = auth_manager._load_json(users_file)
        self.assertIsNone(error)
        self.assertEqual(user["id"], "google-google-subject")
        self.assertNotIn("access_token", stored["person@example.test"])


if __name__ == "__main__":
    unittest.main()
