# -*- coding: utf-8 -*-
"""
Lapisan Persistensi SQLite — Riwayat Pemeriksaan Risiko Jantung
===============================================================
Menyimpan setiap hasil analisis (data klinis, persentase risiko, kategori,
rekomendasi AI, status notifikasi WhatsApp) ke basis data SQLite lokal
(`data/history.db`) agar riwayat bertahan lintas sesi dan dapat dianalisis.
"""
import datetime
import logging
import sqlite3
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "history.db"
log = logging.getLogger("db_store")

_SCHEMA_PEMERIKSAAN = """
CREATE TABLE IF NOT EXISTS pemeriksaan (
    id              TEXT PRIMARY KEY,
    user_id         TEXT,
    nama            TEXT,
    email           TEXT,
    no_wa           TEXT,
    tanggal         TEXT,
    usia            INTEGER,
    jenis_kelamin   TEXT,
    risiko          REAL,
    kategori        TEXT,
    status          TEXT,
    nilai_json      TEXT,
    rekomendasi     TEXT,
    whatsapp_status TEXT,
    consent_at      TEXT,
    consent_version TEXT,
    wa_consent_at   TEXT
);
"""

# Tabel pendukung Asisten WhatsApp dua arah:
#   wa_inbox     -> pesan masuk dari pasien (webhook/manual) beserta balasannya
#   pola_hidup   -> rencana hidup sehat personal per nomor WhatsApp pasien
#   pengingat_log-> kunci (no_wa, tanggal, jenis) agar pengingat harian tidak dobel
_SCHEMA_WA = """
CREATE TABLE IF NOT EXISTS wa_inbox (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    pengirim     TEXT,
    nama         TEXT,
    pesan        TEXT,
    inboxid      TEXT,
    masuk_pada   TEXT,
    diproses     INTEGER DEFAULT 0,
    balasan      TEXT
);
CREATE TABLE IF NOT EXISTS pola_hidup (
    no_wa         TEXT PRIMARY KEY,
    nama          TEXT,
    rencana       TEXT,
    permintaan    TEXT,
    jam_pengingat TEXT,
    hari          TEXT DEFAULT '0,1,2,3,4,5,6',
    dibuat        TEXT,
    diperbarui    TEXT,
    aktif         INTEGER DEFAULT 1
);
CREATE TABLE IF NOT EXISTS pengingat_log (
    no_wa        TEXT,
    tanggal      TEXT,
    jenis        TEXT,
    dikirim_pada TEXT,
    sukses       INTEGER,
    lease_until  REAL,
    PRIMARY KEY (no_wa, tanggal, jenis)
);
CREATE TABLE IF NOT EXISTS wa_chat_logs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     TEXT NOT NULL,
    no_wa       TEXT NOT NULL,
    direction   TEXT NOT NULL,
    message     TEXT NOT NULL,
    status      TEXT DEFAULT 'received',
    inboxid     TEXT DEFAULT '',
    created_at  TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


@contextmanager
def _conn():
    """Open one SQLite connection and always close it after its transaction."""
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Buat seluruh tabel bila belum ada. Aman dipanggil berulang kali."""
    with _conn() as conn:
        conn.executescript(_SCHEMA_PEMERIKSAAN + _SCHEMA_WA)
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_wa_chat_logs_inbox_inbound "
            "ON wa_chat_logs(inboxid, direction) "
            "WHERE inboxid != '' AND direction = 'inbound'"
        )
        kolom = {r[1] for r in conn.execute("PRAGMA table_info(pola_hidup)")}
        if "hari" not in kolom:
            cur =             conn.execute(
                "ALTER TABLE pola_hidup ADD COLUMN hari TEXT DEFAULT '0,1,2,3,4,5,6'")
        kolom_pengingat = {
            r[1] for r in conn.execute("PRAGMA table_info(pengingat_log)")
        }
        if "lease_until" not in kolom_pengingat:
            conn.execute("ALTER TABLE pengingat_log ADD COLUMN lease_until REAL")
        kolom_pemeriksaan = {
            r[1] for r in conn.execute("PRAGMA table_info(pemeriksaan)")
        }
        if "user_id" not in kolom_pemeriksaan:
            conn.execute("ALTER TABLE pemeriksaan ADD COLUMN user_id TEXT")
        for column in ("consent_at", "consent_version", "wa_consent_at"):
            if column not in kolom_pemeriksaan:
                conn.execute(f"ALTER TABLE pemeriksaan ADD COLUMN {column} TEXT")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_pemeriksaan_user_tanggal "
            "ON pemeriksaan(user_id, tanggal DESC)"
        )


def save_pemeriksaan(rec: dict) -> bool:
    """Simpan/perbarui satu catatan pemeriksaan. Mengembalikan True bila sukses.

    Bila catatan dengan id sama sudah ada dan pemanggil tidak menyuplai status
    WA eksplisit, status WhatsApp terbaru dipertahankan — mencegah hasil
    kirim (sent/failed/invalid/skipped) tertimpa 'pending' saat rerun."""
    defaults = {
        "email": "", "no_wa": "", "jenis_kelamin": "",
        "rekomendasi": "", "whatsapp_status": "pending",
        "consent_at": None, "consent_version": None, "wa_consent_at": None,
    }
    data = {**defaults, **rec}
    data["no_wa"] = _wa_key(data.get("no_wa"))
    if not data.get("user_id"):
        log.warning("Menolak menyimpan pemeriksaan tanpa identitas pemilik.")
        return False
    try:
        with _conn() as conn:
            existing = conn.execute(
                "SELECT whatsapp_status FROM pemeriksaan WHERE id=? AND user_id=?",
                (data["id"], data["user_id"]),
            ).fetchone()
            if existing and (rec.get("whatsapp_status") or "pending") == "pending":
                data["whatsapp_status"] = normalize_wa_status(
                    existing["whatsapp_status"])
            cur = conn.execute(
                """INSERT INTO pemeriksaan
                   (id, user_id, nama, email, no_wa, tanggal, usia, jenis_kelamin,
                    risiko, kategori, status, nilai_json, rekomendasi, whatsapp_status,
                    consent_at, consent_version, wa_consent_at)
                   VALUES (:id, :user_id, :nama, :email, :no_wa, :tanggal, :usia,
                           :jenis_kelamin, :risiko, :kategori, :status, :nilai_json,
                           :rekomendasi, :whatsapp_status, :consent_at,
                           :consent_version, :wa_consent_at)
                   ON CONFLICT(id) DO UPDATE SET
                       nama=excluded.nama, email=excluded.email, no_wa=excluded.no_wa,
                       tanggal=excluded.tanggal, usia=excluded.usia,
                       jenis_kelamin=excluded.jenis_kelamin, risiko=excluded.risiko,
                       kategori=excluded.kategori, status=excluded.status,
                       nilai_json=excluded.nilai_json, rekomendasi=excluded.rekomendasi,
                       whatsapp_status=excluded.whatsapp_status,
                       consent_at=excluded.consent_at,
                       consent_version=excluded.consent_version,
                       wa_consent_at=excluded.wa_consent_at
                   WHERE pemeriksaan.user_id=excluded.user_id""",
                data,
            )
        return cur.rowcount > 0
    except Exception:
        log.exception("Gagal menyimpan pemeriksaan.")
        return False


def update_rekomendasi(rid, rekom_text, user_id):
    if not rid or not user_id:
        return False
    try:
        with _conn() as conn:
            cur = conn.execute(
                "UPDATE pemeriksaan SET rekomendasi=? WHERE id=? AND user_id=?",
                (rekom_text or "", rid, user_id))
        return cur.rowcount > 0
    except Exception:
        log.exception("Gagal memperbarui rekomendasi pemeriksaan.")
        return False


def update_whatsapp_status(rid: str, status: str, user_id: str | None = None) -> bool:
    if not rid or not user_id:
        return False
    try:
        with _conn() as conn:
            cur = conn.execute(
                "UPDATE pemeriksaan SET whatsapp_status=? WHERE id=? AND user_id=?",
                (status, rid, user_id))
        return cur.rowcount > 0
    except Exception:
        log.exception("Gagal memperbarui status WhatsApp pemeriksaan.")
        return False


# Nilai baku status notifikasi WhatsApp. Kolom sqlite bertipe TEXT tanpa
# CHECK constraint, jadi 'invalid' langsung tersimpan tanpa migrasi schema;
# fungsi di bawah menormalisasi nilai lama/ tak dikenal agar UI dan export
# selalu konsisten (sent/failed/invalid/skipped/pending).
WA_STATUSES = ("sent", "failed", "invalid", "skipped", "pending")


def normalize_wa_status(val: str) -> str:
    """Petakan nilai status apa pun ke salah satu WA_STATUSES baku."""
    v = (val or "pending").strip().lower()
    if v in WA_STATUSES:
        return v
    if v in ("sukses", "success", "ok", "terkirim", "send"):
        return "sent"
    if v in ("gagal", "error"):
        return "failed"
    if v in ("tidak valid", "nomor_invalid", "number_invalid"):
        return "invalid"
    if v in ("dilewati", "skip", "belum"):
        return "skipped"
    return "pending"


def load_riwayat(user_id: str | None, limit: int = 1000) -> list[dict]:
    """Kembalikan riwayat newest-first dengan skema yang dipakai dashboard
    (dt = objek datetime, tanggal = string tampilan) untuk satu pemilik."""
    if not user_id:
        return []
    try:
        with _conn() as conn:
            rows = conn.execute(
                "SELECT * FROM pemeriksaan WHERE user_id=? "
                "ORDER BY tanggal DESC LIMIT ?", (user_id, max(1, min(int(limit), 1000)))
            ).fetchall()
    except Exception:
        log.exception("Gagal memuat riwayat pemeriksaan pemilik.")
        return []
    out = []
    for r in rows:
        try:
            dt = datetime.datetime.fromisoformat(r["tanggal"])
        except Exception:
            dt = datetime.datetime.now()
        out.append({
            "id": r["id"],
            "nama": r["nama"] or "Pasien",
            "no_wa": r["no_wa"] or "",
            "email": r["email"] or "",
            "dt": dt,
            "tanggal": dt.strftime("%d %b %Y, %H:%M"),
            "usia": r["usia"],
            "risiko": r["risiko"],
            "kategori": r["kategori"],
            "status": r["status"],
            "rekomendasi": r["rekomendasi"] or "",
            "whatsapp_status": normalize_wa_status(r["whatsapp_status"]),
        })
    return out


def get_record(rid: str, user_id: str | None = None) -> dict | None:
    if not rid or not user_id:
        return None
    try:
        with _conn() as conn:
            r = conn.execute(
                "SELECT * FROM pemeriksaan WHERE id=? AND user_id=?",
                (rid, user_id)).fetchone()
        return dict(r) if r else None
    except Exception:
        log.exception("Gagal membaca pemeriksaan pemilik.")
        return None


# ---------------------------------------------------------------------------
# Pendukung Asisten WhatsApp (inbox dua arah, pola hidup, pengingat harian)
# ---------------------------------------------------------------------------


def _digits(no: str) -> str:
    """Kanonisasi nomor WhatsApp Indonesia untuk pencocokan pasien vs pengirim.

    Hanya digit yang dipertahankan, awalan negara '62' dan angka '0' di depan
    dibuang, sehingga '0812xxxx', '62812xxxx', '+62 812-xxxx' dan '812xxxx'
    menghasilkan kunci yang sama. Aman untuk pola nomor Indonesia (nomor lokal
    selalu berawalan 8 setelah kode negara 62 dilepas).
    """
    s = "".join(ch for ch in (no or "") if ch.isdigit())
    if s.startswith("00"):
        s = s[2:]
    s = s.lstrip("0")
    if s.startswith("62"):
        s = s[2:]
    return s.lstrip("0") or ""


def _wa_key(no_wa: str) -> str:
    """Kunci nomor WA konsisten untuk semua variasi format nomor Indonesia."""
    digits = _digits(no_wa)
    return "62" + digits if digits else ""


def log_wa_inbox(pengirim: str, nama: str, pesan: str, inboxid: str = "") -> int | None:
    """Simpan pesan WhatsApp yang masuk dari pasien. Return id baris (None bila gagal)."""
    try:
        with _conn() as conn:
            cur = conn.execute(
                "INSERT INTO wa_inbox (pengirim, nama, pesan, inboxid, masuk_pada) "
                "VALUES (?,?,?,?,?)",
                (pengirim or "", nama or "", pesan or "", inboxid or "", _now()),
            )
            conn.commit()
            return cur.lastrowid
    except Exception:
        return None


def save_wa_chat_log(user_id: str, no_wa: str, direction: str,
                     message: str, status: str = "received",
                     inboxid: str = "") -> int | None:
    """Simpan satu pesan chat WhatsApp milik akun pasien tertentu."""
    if not user_id or not no_wa or not message:
        return None
    try:
        with _conn() as conn:
            cur = conn.execute(
                "INSERT INTO wa_chat_logs "
                "(user_id,no_wa,direction,message,status,inboxid,created_at) "
                "VALUES (?,?,?,?,?,?,?)",
                (user_id, _wa_key(no_wa), direction, message, status, inboxid, _now()),
            )
            conn.commit()
            return cur.lastrowid
    except Exception:
        log.exception("Gagal menyimpan log chat WhatsApp")
        return None


def has_wa_chat_inbound(inboxid: str) -> bool:
    """True bila Fonnte sudah mengirim inboxid yang sama sebelumnya."""
    if not inboxid:
        return False
    try:
        with _conn() as conn:
            row = conn.execute(
                "SELECT 1 FROM wa_chat_logs WHERE inboxid=? AND direction='inbound' LIMIT 1",
                (inboxid,),
            ).fetchone()
        return row is not None
    except Exception:
        log.exception("Gagal memeriksa duplikasi chat WhatsApp")
        return False


def load_wa_chat_logs(user_id: str, no_wa: str = "", limit: int = 100) -> list[dict]:
    """Ambil chat pasien aktif; user_id selalu menjadi batas tenant utama.

    Penyaringan nomor dilakukan setelah kanonisasi agar log lama berformat
    ``08...`` atau ``+628...`` tetap cocok dengan akun pasien.
    """
    if not user_id:
        return []
    try:
        target = _wa_key(no_wa) if no_wa else ""
        batas = max(1, min(int(limit), 500))
        with _conn() as conn:
            rows = conn.execute(
                "SELECT * FROM wa_chat_logs WHERE user_id=? ORDER BY id DESC",
                (user_id,),
            ).fetchall()
        out = []
        for row in rows:
            if target and _wa_key(row["no_wa"]) != target:
                continue
            out.append(dict(row))
            if len(out) >= batas:
                break
        return out
    except Exception:
        log.exception("Gagal memuat log chat WhatsApp")
        return []


def owner_id_by_wa(no_wa: str) -> str | None:
    """Find the account owner for a normalized WhatsApp number."""
    target = _wa_key(no_wa)
    if not target:
        return None
    try:
        with _conn() as conn:
            exact = conn.execute(
                "SELECT user_id FROM pemeriksaan "
                "WHERE no_wa=? AND user_id IS NOT NULL AND user_id!='' "
                "ORDER BY tanggal DESC LIMIT 1",
                (target,),
            ).fetchone()
            if exact:
                return str(exact["user_id"])
            rows = conn.execute(
                "SELECT user_id, no_wa FROM pemeriksaan "
                "WHERE user_id IS NOT NULL AND user_id!='' AND no_wa!='' "
                "ORDER BY tanggal DESC"
            ).fetchall()
        for row in rows:
            if _wa_key(row["no_wa"]) == target:
                return str(row["user_id"])
    except Exception:
        log.exception("Gagal mencari pemilik nomor WhatsApp")
    return None


def ambil_wa_inbox(limit: int = 50, hanya_baru: bool = False) -> list[dict]:
    """Daftar pesan masuk, terbaru lebih dulu."""
    sql = "SELECT * FROM wa_inbox"
    if hanya_baru:
        sql += " WHERE diproses=0"
    sql += " ORDER BY id DESC LIMIT ?"
    try:
        with _conn() as conn:
            rows = conn.execute(sql, (limit,)).fetchall()
        return [dict(r) for r in rows]
    except Exception:
        return []


def tandai_wa_inbox_diproses(row_id: int, balasan: str = "") -> bool:
    try:
        with _conn() as conn:
            conn.execute("UPDATE wa_inbox SET diproses=1, balasan=? WHERE id=?",
                         (balasan or "", row_id))
            conn.commit()
        return True
    except Exception:
        return False


HARI_SEMUA = "0,1,2,3,4,5,6"


def normalize_hari(value) -> str:
    """Petakan pilihan hari (iterable int/str 0-6 atau string 'a,b,c') ke bentuk
    kanonik '0,1,2,3,4,5,6' terurut unik. Empty/None -> semua hari."""
    if value is None or value == "":
        return HARI_SEMUA
    if isinstance(value, str):
        raw = [x for x in value.split(",")]
    else:
        try:
            raw = list(value)
        except TypeError:
            raw = [value]
    hasil = set()
    for x in raw:
        try:
            d = int(str(x).strip())
        except (TypeError, ValueError):
            continue
        if 0 <= d <= 6:
            hasil.add(d)
    if not hasil:
        return HARI_SEMUA
    return ",".join(str(d) for d in sorted(hasil))


def parse_hari(value) -> set[int]:
    """Kembalikan set hari (0=Senin..6=Minggu) dari simpanan; kosong -> semua."""
    norm = normalize_hari(value)
    return {int(x) for x in norm.split(",") if x.isdigit()}


def simpan_pola_hidup(no_wa: str, nama: str, rencana: str, permintaan: str = "",
                     jam_pengingat: str = "07:00", hari: str = HARI_SEMUA) -> bool:
    """Simpan/perbarui rencana hidup sehat personal pasien (satu rencana per nomor)."""
    no_wa = _wa_key(no_wa)
    if not no_wa or not rencana:
        return False
    try:
        datetime.datetime.strptime(jam_pengingat, "%H:%M")
    except (TypeError, ValueError):
        return False
    hari_norm = normalize_hari(hari)
    sekarang = _now()
    try:
        with _conn() as conn:
            lama = conn.execute(
                "SELECT dibuat FROM pola_hidup WHERE no_wa=?", (no_wa,)).fetchone()
            dibuat = lama["dibuat"] if lama else sekarang
            conn.execute(
                """INSERT OR REPLACE INTO pola_hidup
                   (no_wa, nama, rencana, permintaan, jam_pengingat, hari, dibuat, diperbarui, aktif)
                   VALUES (?,?,?,?,?,?,?,?,1)""",
                (no_wa, nama or "", rencana, permintaan or "", jam_pengingat or "07:00",
                 hari_norm, dibuat, sekarang),
            )
            conn.commit()
        return True
    except Exception:
        return False


def muat_pola_hidup(no_wa: str) -> dict | None:
    no_wa = _wa_key(no_wa)
    if not no_wa:
        return None
    try:
        with _conn() as conn:
            r = conn.execute("SELECT * FROM pola_hidup WHERE no_wa=?", (no_wa,)).fetchone()
        return dict(r) if r else None
    except Exception:
        return None


def daftar_pola_hidup(aktif_only: bool = True) -> list[dict]:
    """Semua rencana yang aktif — dipakai thread pengingat harian."""
    sql = "SELECT * FROM pola_hidup"
    if aktif_only:
        sql += " WHERE aktif=1"
    sql += " ORDER BY diperbarui DESC"
    try:
        with _conn() as conn:
            rows = conn.execute(sql).fetchall()
        return [dict(r) for r in rows]
    except Exception:
        return []


def set_pola_hidup_aktif(no_wa: str, aktif: bool) -> bool:
    no_wa = _wa_key(no_wa)
    if not no_wa:
        return False
    try:
        with _conn() as conn:
            cur = conn.execute("UPDATE pola_hidup SET aktif=?, diperbarui=? WHERE no_wa=?",
                               (1 if aktif else 0, _now(), no_wa))
            conn.commit()
        return cur.rowcount > 0
    except Exception:
        return False


def set_jam_pengingat(no_wa: str, jam: str) -> bool:
    """Ubah waktu pengingat tanpa mengubah status aktif rencana pasien."""
    no_wa = _wa_key(no_wa)
    if not no_wa:
        return False
    try:
        datetime.datetime.strptime(jam, "%H:%M")
    except (TypeError, ValueError):
        return False
    try:
        with _conn() as conn:
            cur = conn.execute(
                "UPDATE pola_hidup SET jam_pengingat=?, diperbarui=? WHERE no_wa=?",
                (jam, _now(), no_wa))
            conn.commit()
        return cur.rowcount > 0
    except Exception:
        return False


def pengingat_perlu_dikirim(no_wa: str, tanggal: str, jenis: str) -> bool:
    """True bila pengingat belum berhasil dikirim pada tanggal tersebut."""
    no_wa = _wa_key(no_wa)
    if not no_wa:
        return False
    try:
        with _conn() as conn:
            r = conn.execute(
                "SELECT 1 FROM pengingat_log "
                "WHERE no_wa=? AND tanggal=? AND jenis=? AND sukses=1",
                (no_wa, tanggal, jenis)).fetchone()
        return r is None
    except Exception:
        return False


def klaim_pengingat(
    no_wa: str,
    tanggal: str,
    jenis: str,
    lease_seconds: int = 900,
) -> bool:
    """Atomically lease a reminder so multiple scheduler processes cannot send it."""
    no_wa = _wa_key(no_wa)
    if not no_wa:
        return False
    now = datetime.datetime.now().timestamp()
    try:
        with _conn() as conn:
            cur = conn.execute(
                """INSERT INTO pengingat_log
                   (no_wa, tanggal, jenis, dikirim_pada, sukses, lease_until)
                   VALUES (?, ?, ?, ?, 0, ?)
                   ON CONFLICT(no_wa, tanggal, jenis) DO UPDATE SET
                       dikirim_pada=excluded.dikirim_pada,
                       lease_until=excluded.lease_until
                   WHERE pengingat_log.sukses=0
                     AND (pengingat_log.lease_until IS NULL
                          OR pengingat_log.lease_until < ?)""",
                (no_wa, tanggal, jenis, _now(), now + lease_seconds, now),
            )
        return cur.rowcount == 1
    except Exception:
        log.exception("Gagal mengklaim pengingat harian.")
        return False


def catat_pengingat(no_wa: str, tanggal: str, jenis: str, sukses: bool) -> bool:
    """Catat hasil pengiriman agar pengingat berikutnya tidak dobel hari ini."""
    no_wa = _wa_key(no_wa)
    if not no_wa:
        return False
    try:
        with _conn() as conn:
            conn.execute(
                """INSERT INTO pengingat_log
                   (no_wa, tanggal, jenis, dikirim_pada, sukses, lease_until)
                   VALUES (?, ?, ?, ?, ?, NULL)
                   ON CONFLICT(no_wa, tanggal, jenis) DO UPDATE SET
                       dikirim_pada=excluded.dikirim_pada,
                       sukses=excluded.sukses, lease_until=NULL""",
                (no_wa, tanggal, jenis, _now(), 1 if sukses else 0),
            )
            conn.commit()
        return True
    except Exception:
        return False


def profil_pasien_wa(no_wa: str, jumlah_riwayat: int = 3,
                     user_id: str | None = None) -> dict | None:
    """Summarize the latest screening data for a WhatsApp patient.

    When ``user_id`` is supplied, the clinical context is restricted to that
    account so duplicate phone numbers cannot leak another patient's record.
    """
    target = _digits(no_wa)
    if not target:
        return None
    # Never fall back to an unscoped clinical query. Legacy callers may omit
    # user_id, so resolve the owner from the canonical phone mapping first.
    if not user_id:
        user_id = owner_id_by_wa(no_wa)
    if not user_id:
        return None
    try:
        sql = "SELECT * FROM pemeriksaan WHERE no_wa!=''"
        params: list = []
        sql += " AND user_id=?"
        params.append(user_id)
        sql += " ORDER BY tanggal DESC"
        with _conn() as conn:
            rows = conn.execute(sql, params).fetchall()
    except Exception:
        return None
    cocok = [dict(r) for r in rows if _digits(r["no_wa"]) == target]
    if not cocok:
        return None
    terakhir = cocok[0]
    nilai = {}
    try:
        import json
        nilai = json.loads(terakhir.get("nilai_json") or "{}")
    except Exception:
        nilai = {}
    return {
        "id": terakhir.get("id"),
        "nama": terakhir.get("nama") or "Pasien",
        "no_wa": terakhir.get("no_wa") or no_wa,
        "usia": terakhir.get("usia"),
        "jenis_kelamin": terakhir.get("jenis_kelamin"),
        "risiko": terakhir.get("risiko"),
        "kategori": terakhir.get("kategori"),
        "tanggal": terakhir.get("tanggal"),
        "nilai": nilai,
        "riwayat_risiko": [r.get("risiko") for r in cocok[:jumlah_riwayat]],
    }


def load_all_pemeriksaan(user_id: str | None, limit: int = 100) -> list[dict]:
    """Return records for one owner only.

    Deliberately requiring ``user_id`` prevents an accidental dashboard query
    from becoming a cross-tenant data export. A privileged staff dashboard,
    when required later, must use a separate audited authorization boundary.
    """
    if not user_id:
        return []
    try:
        with _conn() as conn:
            rows = conn.execute(
                "SELECT * FROM pemeriksaan WHERE user_id=? ORDER BY tanggal DESC LIMIT ?",
                (user_id, max(1, min(int(limit), 1000))),
            ).fetchall()
    except Exception:
        log.exception("Gagal memuat semua pemeriksaan.")
        return []
    
    out = []
    for r in rows:
        try:
            dt = datetime.datetime.fromisoformat(r["tanggal"])
        except Exception:
            dt = datetime.datetime.now()
        out.append({
            "id": r["id"],
            "user_id": r["user_id"] or "",
            "nama": r["nama"] or "Pasien",
            "no_wa": r["no_wa"] or "",
            "email": r["email"] or "",
            "dt": dt,
            "tanggal": dt.strftime("%d %b %Y, %H:%M"),
            "usia": r["usia"],
            "jenis_kelamin": r["jenis_kelamin"] or "",
            "risiko": r["risiko"],
            "kategori": r["kategori"],
            "status": r["status"],
            "rekomendasi": r["rekomendasi"] or "",
            "whatsapp_status": normalize_wa_status(r["whatsapp_status"]),
        })
    return out
