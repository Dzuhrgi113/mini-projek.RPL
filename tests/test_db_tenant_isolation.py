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

    def test_whatsapp_variants_resolve_to_one_canonical_patient_number(self):
        record = _record("record-wa", "alice@example.test")
        record["no_wa"] = "+62 812-3456-7890"
        self.assertTrue(db_store.save_pemeriksaan(record))
        self.assertEqual(
            db_store.get_record("record-wa", "alice@example.test")["no_wa"],
            "6281234567890",
        )
        for variant in ("081234567890", "+6281234567890", "6281234567890", "81234567890"):
            with self.subTest(variant=variant):
                self.assertEqual(
                    db_store.owner_id_by_wa(variant), "alice@example.test")

    def test_chat_history_is_tenant_scoped_and_number_normalized(self):
        self.assertIsNotNone(db_store.save_wa_chat_log(
            "alice@example.test", "081234567890", "inbound", "Pesan Alice"))
        self.assertIsNotNone(db_store.save_wa_chat_log(
            "bob@example.test", "081234567890", "inbound", "Pesan Bob"))
        logs = db_store.load_wa_chat_logs(
            "alice@example.test", "+6281234567890", limit=10)
        self.assertEqual([row["message"] for row in logs], ["Pesan Alice"])
        self.assertEqual(logs[0]["no_wa"], "6281234567890")

        with db_store._conn() as conn:
            conn.execute(
                "INSERT INTO wa_chat_logs "
                "(user_id,no_wa,direction,message,status,inboxid,created_at) "
                "VALUES (?,?,?,?,?,?,?)",
                ("alice@example.test", "081234567890", "inbound",
                 "Pesan format lama", "received", "", "2026-11-08T10:00:00"),
            )
        logs = db_store.load_wa_chat_logs(
            "alice@example.test", "6281234567890", limit=10)
        self.assertEqual(
            {row["message"] for row in logs},
            {"Pesan Alice", "Pesan format lama"},
        )

    def test_duplicate_inbound_inboxid_is_rejected(self):
        self.assertIsNotNone(db_store.save_wa_chat_log(
            "alice@example.test", "081234567890", "inbound", "Halo", inboxid="same-id"))
        self.assertIsNone(db_store.save_wa_chat_log(
            "alice@example.test", "081234567890", "inbound", "Halo lagi", inboxid="same-id"))
        self.assertTrue(db_store.has_wa_chat_inbound("same-id"))


if __name__ == "__main__":
    unittest.main()
