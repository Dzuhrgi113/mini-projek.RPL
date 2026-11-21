"""Tests for the configuration and CSRF state boundaries of Google OAuth."""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import google_oauth


class GoogleOAuthConfigTests(unittest.TestCase):
    def test_placeholder_credentials_do_not_enable_sso(self):
        with patch.dict(os.environ, {
            "GOOGLE_CLIENT_ID": "your-google-client-id.apps.googleusercontent.com",
            "GOOGLE_CLIENT_SECRET": "your-google-client-secret",
        }, clear=False):
            self.assertIsNone(google_oauth.get_config())

    def test_state_is_high_entropy_and_unique(self):
        first = google_oauth.new_state()
        second = google_oauth.new_state()
        self.assertNotEqual(first, second)
        self.assertGreaterEqual(len(first), 32)


if __name__ == "__main__":
    unittest.main()
