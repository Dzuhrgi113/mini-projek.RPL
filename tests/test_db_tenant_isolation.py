import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import db_store


def _record(record_id, owner):
    return {
        "id": record_id,
        "user_id": owner,
        "nama": "Patient",
        "tanggal": "2026-11-08T10:00:00",
        "usia": 50,
        "jenis_kelamin": "Female",
        "risiko": 42.0,
        "kategori": "Skor skrining awal model: sedang",
        "status": "Terkirim",
        "nilai_json": "{}",
    }


class TenantHistoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.patches = [
            patch.object(db_store, "DATA_DIR", self.tmp.name),
            patch.object(db_store, "DB_PATH", os.path.join(self.tmp.name, "test.db")),
        ]
        for item in self.patches:
            item.start()
        db_store.init_db()

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.tmp.cleanup()

    def test_history_and_mutations_are_owner_scoped(self):
        self.assertTrue(db_store.save_pemeriksaan(_record("record-a", "alice@example.test")))
        self.assertTrue(db_store.save_pemeriksaan(_record("record-b", "bob@example.test")))
        self.assertEqual(len(db_store.load_riwayat("alice@example.test")), 1)
        self.assertEqual(db_store.load_riwayat(None), [])
        self.assertEqual(db_store.load_all_pemeriksaan(None), [])
        self.assertEqual(len(db_store.load_all_pemeriksaan("alice@example.test")), 1)
        self.assertIsNone(db_store.get_record("record-a", "bob@example.test"))
        self.assertFalse(db_store.update_rekomendasi("record-a", "leak", "bob@example.test"))
        self.assertTrue(db_store.update_rekomendasi("record-a", "private", "alice@example.test"))

    def test_legacy_rows_without_owner_are_not_exposed(self):
        with db_store._conn() as conn:
            conn.execute(
                """INSERT INTO pemeriksaan
                   (id, nama, tanggal, usia, risiko, kategori, status)
                   VALUES ('legacy', 'Legacy', '2026-11-08T10:00:00',
                           50, 20, 'Rendah', 'Terkirim')"""
            )
        self.assertEqual(db_store.load_riwayat("alice@example.test"), [])

    def test_reminder_lease_prevents_parallel_duplicate_and_releases_on_failure(self):
        self.assertTrue(db_store.klaim_pengingat("081234567890", "2026-11-08", "daily"))
        self.assertFalse(db_store.klaim_pengingat("081234567890", "2026-11-08", "daily"))
        self.assertTrue(db_store.catat_pengingat(
            "081234567890", "2026-11-08", "daily", sukses=False))
        self.assertTrue(db_store.klaim_pengingat("081234567890", "2026-11-08", "daily"))
        self.assertTrue(db_store.catat_pengingat(
            "081234567890", "2026-11-08", "daily", sukses=True))
        self.assertFalse(db_store.klaim_pengingat("081234567890", "2026-11-08", "daily"))


if __name__ == "__main__":
    unittest.main()
