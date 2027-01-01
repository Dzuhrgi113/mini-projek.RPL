import os
import base64
from email import message_from_bytes
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import auth_manager
import gmail_otp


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
        self.assertEqual(result, {
            "status": "REQUEST_ACCEPTED", "delivery_status": "SENT",
            "delivery_reason": "SENT",
        })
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
        self.assertEqual(result, {
            "status": "REQUEST_ACCEPTED", "delivery_status": "FAILED",
            "delivery_reason": "SMTP_ERROR",
        })
        remove_token.assert_called_once_with("secret-token")

    def test_otp_is_six_digits_hashed_and_verifiable(self):
        with tempfile.TemporaryDirectory() as directory:
            token_file = os.path.join(directory, "reset_tokens.json")
            with patch.object(auth_manager, "DATA_DIR", directory), \
                 patch.object(auth_manager, "TOKENS_FILE", token_file):
                code = auth_manager.create_password_reset_token("person@example.test")
                stored = auth_manager._load_json(token_file)
                verified = auth_manager.verify_password_reset_code("person@example.test", code)
                wrong_code = f"{(int(code) + 1) % 1_000_000:06d}"
                wrong = auth_manager.verify_password_reset_code("person@example.test", wrong_code)
        self.assertEqual(len(code), 6)
        self.assertTrue(code.isdigit())
        self.assertNotIn(code, str(stored))
        self.assertIsNotNone(verified)
        self.assertIsNone(wrong)

    def test_resending_code_invalidates_the_previous_code(self):
        with tempfile.TemporaryDirectory() as directory:
            token_file = os.path.join(directory, "reset_tokens.json")
            with patch.object(auth_manager, "DATA_DIR", directory), \
                 patch.object(auth_manager, "TOKENS_FILE", token_file):
                first = auth_manager.create_password_reset_token("person@example.test")
                second = auth_manager.create_password_reset_token("person@example.test")
                first_still_valid = auth_manager.verify_password_reset_code("person@example.test", first)
                second_valid = auth_manager.verify_password_reset_code("person@example.test", second)
        self.assertIsNone(first_still_valid)
        self.assertIsNotNone(second_valid)

    def test_five_wrong_codes_lock_out_the_active_otp(self):
        with tempfile.TemporaryDirectory() as directory:
            token_file = os.path.join(directory, "reset_tokens.json")
            with patch.object(auth_manager, "DATA_DIR", directory), \
                 patch.object(auth_manager, "TOKENS_FILE", token_file):
                code = auth_manager.create_password_reset_token("person@example.test")
                wrong_code = f"{(int(code) + 1) % 1_000_000:06d}"
                results = [
                    auth_manager.verify_password_reset_code("person@example.test", wrong_code)
                    for _ in range(5)
                ]
                after_lockout = auth_manager.verify_password_reset_code(
                    "person@example.test", code
                )
                stored = next(iter(auth_manager._load_json(token_file).values()))
        self.assertEqual(results, [None] * 5)
        self.assertIsNone(after_lockout)
        self.assertTrue(stored["used"])
        self.assertEqual(stored["attempts"], 5)

    def test_expired_otp_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            token_file = os.path.join(directory, "reset_tokens.json")
            with patch.object(auth_manager, "DATA_DIR", directory), \
                 patch.object(auth_manager, "TOKENS_FILE", token_file):
                code = auth_manager.create_password_reset_token("person@example.test")
                tokens = auth_manager._load_json(token_file)
                next(iter(tokens.values()))["expires_at"] = 0
                auth_manager._save_json(token_file, tokens)
                verified = auth_manager.verify_password_reset_code(
                    "person@example.test", code
                )
        self.assertIsNone(verified)

    def test_failed_attempt_is_not_reported_as_persisted_when_storage_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            token_file = os.path.join(directory, "reset_tokens.json")
            with patch.object(auth_manager, "DATA_DIR", directory), \
                 patch.object(auth_manager, "TOKENS_FILE", token_file):
                code = auth_manager.create_password_reset_token("person@example.test")
                with patch.object(auth_manager, "_save_json", return_value=False):
                    verified = auth_manager.verify_password_reset_code(
                        "person@example.test", "000000" if code != "000000" else "000001"
                    )
        self.assertIsNone(verified)

    def test_password_reset_with_valid_code_is_one_time(self):
        with tempfile.TemporaryDirectory() as directory:
            token_file = os.path.join(directory, "reset_tokens.json")
            users_file = os.path.join(directory, "users.json")
            with patch.object(auth_manager, "DATA_DIR", directory), \
                 patch.object(auth_manager, "TOKENS_FILE", token_file), \
                 patch.object(auth_manager, "USERS_FILE", users_file):
                auth_manager._save_json(users_file, {"person@example.test": {"email": "person@example.test"}})
                code = auth_manager.create_password_reset_token("person@example.test")
                success, _ = auth_manager.complete_password_reset_with_code(
                    "person@example.test", code, "new-password-123"
                )
                second_success, _ = auth_manager.complete_password_reset_with_code(
                    "person@example.test", code, "another-password-123"
                )
                stored_user = auth_manager._load_json(users_file)["person@example.test"]
        self.assertTrue(success)
        self.assertFalse(second_success)
        self.assertTrue(auth_manager.verify_password("new-password-123", stored_user["password_hash"]))

    def test_concurrent_password_resets_can_consume_otp_only_once(self):
        with tempfile.TemporaryDirectory() as directory:
            token_file = os.path.join(directory, "reset_tokens.json")
            users_file = os.path.join(directory, "users.json")
            with patch.object(auth_manager, "DATA_DIR", directory), \
                 patch.object(auth_manager, "TOKENS_FILE", token_file), \
                 patch.object(auth_manager, "USERS_FILE", users_file):
                auth_manager._save_json(users_file, {
                    "person@example.test": {"email": "person@example.test"}
                })
                code = auth_manager.create_password_reset_token("person@example.test")
                with ThreadPoolExecutor(max_workers=2) as pool:
                    results = list(pool.map(
                        lambda password: auth_manager.complete_password_reset_with_code(
                            "person@example.test", code, password
                        ),
                        ("first-password-123", "second-password-123"),
                    ))
                stored_user = auth_manager._load_json(users_file)["person@example.test"]
        self.assertEqual(sum(success for success, _ in results), 1)
        self.assertTrue(
            auth_manager.verify_password("first-password-123", stored_user["password_hash"])
            or auth_manager.verify_password("second-password-123", stored_user["password_hash"])
        )

    def test_request_reports_gmail_delivery_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(auth_manager, "RESET_LIMIT_DB", os.path.join(directory, "limits.db")), \
                 patch.object(auth_manager, "get_user_by_email", return_value={"name": "Patient"}), \
                 patch.object(auth_manager, "create_password_reset_token", return_value="987654"), \
                 patch.object(auth_manager, "_delete_password_reset_token"), \
                 patch.object(auth_manager, "send_password_reset_email",
                              return_value={"success": False, "status": "SMTP_ERROR"}):
                result = auth_manager.request_password_reset("person@example.test")
        self.assertEqual(result["delivery_status"], "FAILED")

    def test_request_reports_rate_limit_without_sending(self):
        with patch.object(auth_manager, "_allow_password_reset_request", return_value=False), \
             patch.object(auth_manager, "send_password_reset_email") as send_email:
            result = auth_manager.request_password_reset("person@example.test")
        self.assertEqual(result["delivery_status"], "RATE_LIMITED")
        send_email.assert_not_called()

    def test_gmail_api_message_targets_user_and_contains_otp(self):
        with patch.dict(os.environ, {
            "GMAIL_OTP_CLIENT_ID": "otp-client.apps.googleusercontent.com",
            "GMAIL_OTP_CLIENT_SECRET": "otp-secret",
            "GMAIL_OTP_REDIRECT_URI": "http://localhost:8765/",
            "GMAIL_OTP_REFRESH_TOKEN": "otp-refresh",
            "GMAIL_OTP_SENDER_EMAIL": "sender@example.test",
        }, clear=False), patch.object(gmail_otp, "_access_token", return_value="access-token"), \
             patch.object(gmail_otp.httpx, "post", return_value=Mock(status_code=200)) as api_post:
            result = gmail_otp.send_reset_code("patient@example.test", "381204", "Patient")
        raw = api_post.call_args.kwargs["json"]["raw"]
        parsed = message_from_bytes(base64.urlsafe_b64decode(raw))
        decoded_parts = " ".join(
            part.get_payload(decode=True).decode(part.get_content_charset() or "utf-8")
            for part in parsed.walk() if part.get_content_maintype() == "text"
        )
        self.assertTrue(result["success"])
        self.assertEqual(parsed["To"], "patient@example.test")
        self.assertIn("381204", decoded_parts)
        self.assertNotIn("http://", decoded_parts)

    def test_dedicated_gmail_otp_client_is_selected_independently(self):
        with patch.dict(os.environ, {
            "GMAIL_OTP_CLIENT_ID": "otp-client.apps.googleusercontent.com",
            "GMAIL_OTP_CLIENT_SECRET": "otp-secret",
            "GOOGLE_CLIENT_ID": "login-client.apps.googleusercontent.com",
            "GOOGLE_CLIENT_SECRET": "login-secret",
        }, clear=False), patch.object(
            gmail_otp, "send_reset_code",
            return_value={"success": True, "status": "GMAIL_API_ACCEPTED"},
        ) as send_code:
            result = auth_manager.send_password_reset_email(
                "patient@example.test", "481209", "Patient"
            )
        send_code.assert_called_once_with("patient@example.test", "481209", "Patient")
        self.assertEqual(result["status"], "GMAIL_API_ACCEPTED")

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
