# -*- coding: utf-8 -*-
"""
Notifikasi WhatsApp Gateway — Pengiriman Hasil & Rekomendasi
============================================================
Mengirim ringkasan hasil analisis risiko jantung ke nomor WhatsApp pasien
melalui gateway eksternal. Provider didukung (baca dari environment/.env):
  - fonnte : https://fonnte.com  (token di WHATSAPP_API_KEY)
  - custom : endpoint POST bebas  (WHATSAPP_API_URL + WHATSAPP_API_KEY)
  - cloud  : WhatsApp Cloud API  (WHATSAPP_API_URL + WHATSAPP_API_KEY)

Konfigurasi dibaca SECARA DINAMIS setiap pemanggilan (bukan saat import),
sehingga perubahan pada file .env langsung berlaku tanpa restart server.
Bila gateway belum dikonfigurasi, is_configured() False dan pemanggil
(Auto-send di app.py) akan menandai status 'skipped' secara senyap.

Fitur Asisten WhatsApp (butuh gateway aktif):
  - Dua arah  : webhook Fonnte -> proses_balasan() -> jawaban AI (9Router)
  - Rencana   : permintaan "atur jadwal/diet" -> rencana personal -> simpan SQLite
  - Pengingat : thread latar belakang pengirim pengingat harian yang variatif
  - Batas teks: pesan panjang dipecah aman untuk layar HP dan batas gateway

Penerima webhook butuh URL publik (mis. tunnel ngrok/cloudflared) yang
menunjuk ke port lokal, karena Fonnte mengirim POST dari sisi mereka.
"""
import datetime
import hmac
import json
import logging
import os
import re
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import quote

try:
    import httpx
except ImportError:  # pragma: no cover
    httpx = None

try:
    import ai_router
except ImportError:  # pragma: no cover
    ai_router = None

try:
    import db_store
except ImportError:  # pragma: no cover
    db_store = None

try:
    import ai_safety
except ImportError:  # pragma: no cover
    ai_safety = None

log = logging.getLogger("whatsapp_notifier")

# Batas aman panjang pesan satu balon WhatsApp untuk gateway lokal.
WA_MAX_CHARS_DEFAULT = 900
WEBHOOK_MAX_BODY_BYTES = 10 * 1024
WEBHOOK_MAX_MESSAGE_CHARS = 4000
_WEBHOOK_WORKERS = threading.BoundedSemaphore(16)
_WEBHOOK_RATE_LOCK = threading.Lock()
_WEBHOOK_RATE = {}


def _cfg() -> tuple[str, str, str]:
    """Baca konfigurasi gateway terbaru dari environment setiap saat."""
    provider = (os.getenv("WHATSAPP_PROVIDER", "").strip().lower()
                or ("fonnte" if os.getenv("FONNTE_TOKEN", "").strip() else ""))
    api_url = os.getenv("WHATSAPP_API_URL", "").strip()
    api_token = (os.getenv("FONNTE_TOKEN", "").strip()
                 or os.getenv("WHATSAPP_API_KEY", "").strip())
    return provider, api_url, api_token


def normalize_wa_number(no: str) -> str:
    """Normalize Indonesian WhatsApp numbers to the canonical ``628...`` form."""
    digits = re.sub(r"[^0-9]", "", str(no or ""))
    if digits.startswith("00"):
        digits = digits[2:]
    if digits.startswith("08"):
        return "62" + digits[1:]
    if digits.startswith("8"):
        return "62" + digits
    if digits.startswith("0"):
        return "62" + digits[1:]
    return digits


def normalize_number(no: str) -> str:
    """Backward-compatible alias for :func:`normalize_wa_number`."""
    return normalize_wa_number(no)


def is_valid_number(no: str) -> bool:
    """Validasi nomor WhatsApp tujuan: dinormalisasi lalu dicek panjangnya.
    Nomor Indonesia yang valid berkisar 10-15 digit internasional (9-14 digit lokal)."""
    n = normalize_number(no)
    return n.startswith("62") and 10 <= len(n) <= 15


def is_configured() -> bool:
    provider, _, api_token = _cfg()
    return bool(provider in ("fonnte", "custom", "cloud") and api_token and httpx is not None)


def diagnose() -> dict:
    """Kembalikan ringkasan konfigurasi untuk keperluan debug (tanpa token penuh)."""
    provider, api_url, api_token = _cfg()
    return {
        "provider": provider or "(kosong)",
        "api_url": api_url or "(kosong)",
        "token_present": bool(api_token),
        "httpx_available": httpx is not None,
        "configured": is_configured(),
    }


def build_wa_link(no: str, pesan: str) -> str:
    """Tautan wa.me dengan pesan terisi otomatis (untuk kirim manual)."""
    n = normalize_number(no) or "6281234567890"
    return f"https://wa.me/{n}?text={quote(pesan)}"


def _parse_fonnte_response(resp) -> tuple[bool, str]:
    """Artikan balasan Fonnte. Fonnte bisa mengembalikan HTTP 200 dengan
    body JSON {"status":false,"message":"..."} (mis. nomor ditolak karena
    belum terdaftar), jadi body harus ikut diperiksa."""
    if resp.status_code != 200:
        return False, f"HTTP {resp.status_code}: {resp.text[:200]}"
    try:
        body = json.loads(resp.text)
    except (ValueError, TypeError):
        return True, resp.text[:200] or "Terkirim"
    if isinstance(body, dict) and body.get("status") is False:
        msg = body.get("message") or body.get("reason") or "ditolak gateway"
        return False, f"Fonnte: {msg}"
    return True, "Terkirim"


def send_whatsapp(no: str, pesan: str, inboxid: str = "") -> tuple[bool, str]:
    """Kirim pesan via gateway ke NOMOR APA PUN (termasuk nomor pasien baru
    yang belum terdaftar di kontak gateway). Mengembalikan (sukses, status).
    Bila `inboxid` diisi (payload webhook Fonnte), jawaban dikirim sebagai
    balasan langsung pada pesan pasien tersebut."""
    if httpx is None:
        return False, "Library 'httpx' tidak tersedia."

    provider, api_url, api_token = _cfg()
    if not (provider in ("fonnte", "custom", "cloud") and api_token):
        return False, "Gateway WhatsApp belum dikonfigurasi (isi WHATSAPP_* di file .env)."

    n = normalize_number(no)
    if not is_valid_number(n):
        return False, "Nomor WhatsApp tujuan tidak valid — gunakan format 08xxxxxxxxxx atau +62xxxxxxxxxx."

    try:
        if provider == "fonnte":
            url = api_url or "https://api.fonnte.com/send"
            body = {
                "target": n,
                "message": pesan,
                "country": "62",
                # Izinkan pengiriman ke nomor YANG BELUM ADA di daftar
                # kontak Fonnte — wajib untuk pasien baru.
                "unregister": "true",
            }
            if inboxid:
                # Balasan berantai pada pesan masuk (parameter resmi Fonnte).
                body["inboxid"] = inboxid
            resp = httpx.post(
                url,
                headers={"Authorization": api_token},
                data=body,
                timeout=20,
            )
            # Fonnte membalas JSON {"status":false,"message":"..."} dengan
            # HTTP 200 bila penolakan terjadi — periksa body, bukan kode saja.
            ok, detail = _parse_fonnte_response(resp)
        elif provider == "cloud":
            if not api_url:
                return False, "WHATSAPP_API_URL (endpoint graph.facebook.com) belum diisi."
            resp = httpx.post(
                api_url,
                headers={"Authorization": f"Bearer {api_token}"},
                json={"messaging_product": "whatsapp", "to": n,
                      "type": "text", "text": {"body": pesan}},
                timeout=20,
            )
        else:  # custom
            if not api_url:
                return False, "WHATSAPP_API_URL belum diisi di file .env."
            resp = httpx.post(
                api_url,
                headers={"Authorization": f"Bearer {api_token}"},
                json={"to": n, "number": n, "message": pesan},
                timeout=20,
            )
        if provider != "fonnte":
            ok = resp.status_code == 200
            detail = resp.text[:200]
        result = "Terkirim" if ok else (detail or f"HTTP {resp.status_code}")
        log.info("send_whatsapp provider=%s to=%s ok=%s detail=%s", provider, n, ok, result)
        return ok, result
    except Exception as e:  # noqa: BLE001
        log.exception("send_whatsapp error")
        return False, f"Galat pengiriman: {e}"


# ---------------------------------------------------------------------------
# Konfigurasi & pengaman panjang pesan untuk asisten WhatsApp
# ---------------------------------------------------------------------------


def _wa_cfg() -> dict:
    """Baca konfigurasi asisten WhatsApp secara dinamis setiap pemanggilan."""
    def _inti(nama, bawahan):
        try:
            return int(os.getenv(nama, bawahan))
        except (TypeError, ValueError):
            return bawahan
    return {
        "webhook_aktif": os.getenv("WA_WEBHOOK_ENABLED", "false").strip().lower() == "true",
        "webhook_host": os.getenv("WA_WEBHOOK_HOST", "127.0.0.1").strip() or "127.0.0.1",
        "webhook_port": _inti("WA_WEBHOOK_PORT", 8599),
        "webhook_path": os.getenv("WA_WEBHOOK_PATH", "/wa/webhook").strip() or "/wa/webhook",
        "webhook_token": os.getenv("WA_WEBHOOK_TOKEN", "").strip(),
        "pengingat_aktif": os.getenv("WA_REMINDER_ENABLED", "true").strip().lower() != "false",
        "pengingat_jeda_menit": max(1, _inti("WA_REMINDER_INTERVAL", 5)),
        "maks_karakter": max(200, _inti("WA_MAX_CHARS", WA_MAX_CHARS_DEFAULT)),
    }


def format_untuk_wa(teks: str) -> str:
    """Ubah narasi markdown aplikasi menjadi teks polos yang rapi di WhatsApp.

    WhatsApp memakai *tebal* (satu asterisk), bukan **tebal** gaya markdown, jadi
    tanda markdown harus dikonversi agar tidak tampil mentah di layar pasien.
    """
    if not teks:
        return ""
    t = str(teks)
    t = re.sub(r"```[a-zA-Z]*", "", t)
    t = t.replace("```", "")
    t = re.sub(r"^#{1,6}\s*", "", t, flags=re.MULTILINE)     # judul markdown
    t = re.sub(r"\*\*(.+?)\*\*", r"*\1*", t, flags=re.S)      # **bold** -> *bold*
    t = re.sub(r"__(.+?)__", r"_\1_", t, flags=re.S)
    t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", t)   # tautan markdown
    t = t.replace("---", "·")
    t = re.sub(r"[ \t]+\r?\n", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def batasi_teks(teks: str, maksimal: int | None = None) -> str:
    """Potong teks ke batas aman, mengusahakan potongan pada akhir kalimat."""
    batas = maksimal or _wa_cfg()["maks_karakter"]
    t = (teks or "").strip()
    if len(t) <= batas:
        return t
    potongan = t[:batas]
    titik = max(potongan.rfind(". "), potongan.rfind("! "), potongan.rfind("? "),
                potongan.rfind("\n"))
    if titik > batas * 0.5:
        potongan = potongan[:titik + 1]
    return potongan.strip() + " …"


def pecah_pesan(teks: str, maksimal: int | None = None) -> list[str]:
    """Pecah teks panjang menjadi beberapa balon WhatsApp.

    Pemotongan diupayakan pada akhir kalimat atau pergantian baris agar kata
    tidak terputus. Ruang untuk penanda urutan "(i/n) " ikut diperhitungkan
    sehingga jumlah akhir setiap balon tetap di bawah batas gateway.
    """
    batas = maksimal or _wa_cfg()["maks_karakter"]
    t = (teks or "").strip()
    if not t:
        return []
    if len(t) <= batas:
        return [t]
    ruang = max(1, batas - 20)
    potongan = []
    while True:
        potongan, sisa = [], t
        while sisa:
            g = sisa[:ruang]
            if len(sisa) > ruang:
                patah = max(g.rfind(". "), g.rfind("! "), g.rfind("? "),
                            g.rfind("\n"), g.rfind(" "))
                if patah > ruang * 0.4:
                    g = g[:patah + 1]
            potongan.append(g.strip())
            sisa = sisa[len(g):].strip()
        potongan = [p for p in potongan if p]
        lebar = len(str(len(potongan)))
        prefix_len = len(f"({len(potongan):0{lebar}d}/{len(potongan)}) ")
        ruang_baru = max(1, batas - prefix_len)
        if ruang_baru == ruang:
            break
        ruang = ruang_baru
    if len(potongan) == 1:
        return potongan
    lebar = len(str(len(potongan)))
    balon = [f"({i + 1:0{lebar}d}/{len(potongan)}) {p}"
             for i, p in enumerate(potongan)]
    return balon


def kirim_wa(no: str, pesan: str, inboxid: str = "") -> tuple[bool, str]:
    """Format, pecah, lalu kirim pesan panjang ke satu nomor. Return (sukses, info)."""
    balon = pecah_pesan(format_untuk_wa(pesan))
    if not balon:
        return False, "Pesan kosong, tidak dikirim."
    info = []
    for idx, isi in enumerate(balon):
        ok, hasil = send_whatsapp(no, isi, inboxid if idx == 0 else "")
        info.append(hasil)
        if not ok:
            return False, "; ".join(info)
    return True, "; ".join(info) or "Terkirim"


# ---------------------------------------------------------------------------
# Chat dua arah: deteksi niat, generator balasan, pemasuk webhook
# ---------------------------------------------------------------------------

KATA_DARURAT = (
    "nyeri dada", "sesak napas", "sesak nafas", "pingsan",
    "jantung seperti ditekan", "jantung berdebar", "keringat dingin",
    "lemas", "kebas", "stroke", "lumpuh", "pusing hebat", "muntah darah",
)
# Pasien jarang menulis frasa utuh: 'dada saya nyeri' harus tetap dikenali. Maka
# selain daftar frasa di atas, cocokkan juga pasangan kata kunci yang boleh
# terpisah oleh kata lain dalam satu kalimat.
KOMBINASI_DARURAT = (
    ("nyeri", "dada"), ("sakit", "dada"), ("sesak", "napas"), ("sesak", "nafas"),
    ("keringat", "dingin"), ("jantung", "berdebar"), ("pusing", "hebat"),
    ("dada", "seperti ditekan"), ("separuh", "tubuh"), ("lumpuh", "muka"),
)
KATA_RENCANA = (
    "atur jadwal", "jadwal olahraga", "jadwal saya", "tips diet", "diet jantung",
    "menu makan", "pola hidup", "hidup sehat", "rencana", "program sehat",
    "pengingat", "pengingat minum", "jadwalkan", "olahraga saya",
)
_PERINTAH_JAM = re.compile(
    r"\b(?:ubah|ganti|atur)\b.*?\b(?:jadwal|pengingat|jam)\b.*?"
    r"\b(?:jam\s*)?([01]?\d|2[0-3])[:.]([0-5]\d)\b",
    re.IGNORECASE,
)
_PERINTAH_MATI = ("hentikan pengingat", "stop pengingat", "nonaktifkan pengingat",
                  "matikan pengingat", "berhenti pengingat")
_PERINTAH_AKTIF = ("aktifkan pengingat", "nyalakan pengingat", "mulai pengingat")


def deteksi_intent(teks: str) -> str:
    """Klasifikasi pesan pasien: 'darurat', 'rencana', atau 'tanya'.

    Niat darurat diperiksa lebih dulu dan dengan pencocokan longgar (frasa utuh
    ATAU pasangan kata yang terpisah), karena melewatkan gejala bahaya jauh lebih
    berbahaya daripada memberi peringatan darurat yang tidak perlu.
    """
    t = (teks or "").lower()
    if any(k in t for k in KATA_DARURAT):
        return "darurat"
    if any(all(kata in t for kata in pasangan) for pasangan in KOMBINASI_DARURAT):
        return "darurat"
    if any(k in t for k in KATA_RENCANA):
        return "rencana"
    return "tanya"


def _sapaan(nama: str) -> str:
    """Ambil kata pertama nama pasien untuk sapaan akrab di WhatsApp."""
    kata = (nama or "").strip().split()
    return kata[0] if kata else "Bapak/Ibu"


def _balasan_darurat(nama: str) -> str:
    """Balasan keselamatan saat AI tidak dapat dihubungi — tetap aman dikirim."""
    return (
        f"{_sapaan(nama)}, gejala yang Anda sebutkan bisa menandakan keadaan "
        "darurat jantung. SEGERA ke IGD terdekat atau telepon 119 / minta "
        "pengantaran sekarang. Jangan tunggu gejala reda sendiri."
    )


def _balasan_ai_gagal(nama: str) -> str:
    return (
        f"Terima kasih sudah bertanya, {_sapaan(nama)}. Asisten AI sedang tidak "
        "dapat dihubungi, jadi pertanyaan Anda kami catat dan akan dijawab "
        "perawat/klinik. Untuk keluhan mendadak seperti nyeri dada atau sesak "
        "berat, segera ke IGD. Catatan: edukasi awal, bukan pengganti dokter."
    )


def proses_balasan(pengirim: str, pesan: str, nama: str = "",
                   inboxid: str = "", kirim: bool = True) -> dict:
    """Satu titik masuk untuk pesan WhatsApp yang masuk (webhook maupun manual).

    Alur: simpan ke inbox -> kenali niat -> ambil riwayat klinis dari SQLite ->
    minta model utama 9Router menyusun jawaban -> (bila meminta jadwal/diet)
    simpan rencana pola hidup -> kirim balasan berantai via inboxid Fonnte.
    """
    hasil = {
        "pengirim": pengirim, "nama": nama, "pesan": pesan,
        "intent": deteksi_intent(pesan), "balasan": "", "dikirim": False,
        "info": "", "rencana_baru": False,
    }
    row_id = db_store.log_wa_inbox(pengirim, nama, pesan, inboxid) if db_store else None

    profil = db_store.profil_pasien_wa(pengirim) if db_store else None
    if profil and not nama:
        nama = profil.get("nama") or ""
    hasil["nama"] = nama

    balasan = None
    teks_bawah = (pesan or "").lower()
    pola_tersimpan = db_store.muat_pola_hidup(pengirim) if db_store else None
    perintah_jam = _PERINTAH_JAM.search(pesan or "")
    if hasil["intent"] == "darurat":
        balasan = _balasan_darurat(nama)
    elif perintah_jam:
        jam = f"{int(perintah_jam.group(1)):02d}:{perintah_jam.group(2)}"
        if pola_tersimpan and db_store.set_jam_pengingat(pengirim, jam):
            balasan = f"Siap, {_sapaan(nama)}. Pengingat harian Anda diubah menjadi pukul {jam}."
        else:
            balasan = ("Belum ada rencana hidup sehat tersimpan. Minta saya membuat "
                       "rencana terlebih dahulu, lalu atur kembali jam pengingat.")
    elif any(perintah in teks_bawah for perintah in _PERINTAH_MATI + _PERINTAH_AKTIF):
        aktif = not any(perintah in teks_bawah for perintah in _PERINTAH_MATI)
        sukses = bool(pola_tersimpan and db_store and
                      db_store.set_pola_hidup_aktif(pengirim, aktif))
        if sukses:
            status = "diaktifkan kembali" if aktif else "dinonaktifkan"
            balasan = f"Pengingat harian Anda sudah {status}. Balas chat ini jika ingin mengubahnya."
        else:
            balasan = "Belum ada rencana pengingat tersimpan untuk nomor ini."
    elif ai_router is not None:
        try:
            if hasil["intent"] == "rencana":
                balasan = ai_router.rencana_pola_hidup(pesan, profil, nama)
                if balasan and (ai_safety is None
                                or not ai_safety.is_safe_patient_text(balasan)):
                    log.warning("Rencana AI ditolak oleh pemeriksaan keselamatan.")
                    balasan = None
                if balasan and db_store and pengirim:
                    jam_diminta = _PERINTAH_JAM.search(pesan or "")
                    jam = (f"{int(jam_diminta.group(1)):02d}:{jam_diminta.group(2)}"
                           if jam_diminta else "07:00")
                    if db_store.simpan_pola_hidup(pengirim, nama, balasan,
                                                 permintaan=pesan,
                                                 jam_pengingat=jam):
                        hasil["rencana_baru"] = True
                        balasan = (
                            "Rencana harian Anda sudah tersimpan dan pengingat "
                            "otomatis aktif:\n\n" + balasan +
                            "\n\nBalas 'ubah jadwal jam HH:MM' untuk menggeser "
                            "waktu pengingat.")
            else:
                balasan = ai_router.jawab_konsultasi_wa(pesan, profil, nama)
        except Exception as err:  # noqa: BLE001
            log.warning("proses_balasan AI error: %s", err)
            balasan = None

    if balasan and (ai_safety is None
                    or not ai_safety.is_safe_patient_text(balasan)):
        log.warning("Balasan AI ditolak oleh pemeriksaan keselamatan.")
        balasan = None
    if not balasan:
        balasan = (_balasan_darurat(nama) if hasil["intent"] == "darurat"
                   else _balasan_ai_gagal(nama))
    balasan = format_untuk_wa(balasan)
    hasil["balasan"] = balasan

    if kirim:
        if not is_configured():
            hasil["info"] = "Gateway belum dikonfigurasi — balasan tidak dikirim."
        else:
            ok, info = kirim_wa(pengirim, balasan, inboxid)
            hasil["dikirim"], hasil["info"] = ok, info
    else:
        hasil["info"] = "balasan hanya ditampilkan di layar (mode uji)."
    if row_id is not None and db_store:
        db_store.tandai_wa_inbox_diproses(row_id, balasan)
    log.info("proses_balasan intent=%s pengirim=%s dikirim=%s",
             hasil["intent"], pengirim, hasil["dikirim"])
    return hasil


class _WebhookHandler(BaseHTTPRequestHandler):
    """Penerima webhook Fonnte (pesan masuk pasien)."""

    def _jawab(self, kode: int, isi: dict) -> None:
        raw = json.dumps(isi).encode("utf-8")
        self.send_response(kode)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        try:
            self.wfile.write(raw)
        except Exception:  # koneksi klien putus
            pass

    def do_GET(self):  # noqa: N802 - dipanggil http.server
        """Cek hidup (health check) untuk keperluan tunnel/monitoring."""
        self._jawab(200, {"status": "aktif", "layanan": "asisten-whatsapp"})

    def do_POST(self):  # noqa: N802 - dipanggil http.server
        cfg = _wa_cfg()
        jalur, _, kueri = self.path.partition("?")
        if jalur.rstrip("/") != cfg["webhook_path"].rstrip("/"):
            return self._jawab(404, {"status": "not found"})
        token_kueri = (urllib.parse.parse_qs(kueri).get("token") or [""])[0]
        token_header = self.headers.get("x-webhook-token", "")
        token_saya = cfg["webhook_token"]
        if not token_saya:
            log.warning("WA_WEBHOOK_TOKEN kosong — permintaan ditolak demi keamanan.")
            return self._jawab(403, {"status": "token server belum diatur"})
        tersedia = token_kueri or token_header
        if not tersedia or not hmac.compare_digest(tersedia, token_saya):
            return self._jawab(403, {"status": "token salah"})

        remote_ip = self.client_address[0] if self.client_address else "unknown"
        if not _webhook_rate_allowed(remote_ip):
            return self._jawab(429, {"status": "terlalu banyak permintaan"})
        if self.headers.get("Transfer-Encoding"):
            return self._jawab(400, {"status": "transfer encoding tidak didukung"})
        panjang_raw = self.headers.get("Content-Length")
        if panjang_raw is None or not panjang_raw.isdigit():
            return self._jawab(411, {"status": "content length wajib valid"})
        if len(panjang_raw) > 5:
            return self._jawab(413, {"status": "payload terlalu besar"})
        panjang = int(panjang_raw)
        if panjang <= 0:
            return self._jawab(400, {"status": "payload kosong"})
        if panjang > WEBHOOK_MAX_BODY_BYTES:
            return self._jawab(413, {"status": "payload terlalu besar"})
        self.connection.settimeout(5)
        mentah = self.rfile.read(panjang)
        if len(mentah) != panjang:
            return self._jawab(400, {"status": "payload tidak lengkap"})
        data = {}
        ctype = (self.headers.get("Content-Type") or "").lower()
        try:
            if "json" in ctype or mentah.strip().startswith(b"{"):
                data = json.loads(mentah.decode("utf-8", "replace") or "{}")
            else:
                data = {k: v[0] for k, v in
                        urllib.parse.parse_qs(mentah.decode("utf-8", "replace")).items()}
        except (ValueError, UnicodeError):
            return self._jawab(422, {"status": "payload tidak valid"})
        if not isinstance(data, dict):
            return self._jawab(422, {"status": "payload harus berupa objek"})

        pengirim = str(data.get("sender") or data.get("number") or "").strip()
        isi_pesan = re.sub(
            r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "",
            str(data.get("message") or data.get("text") or ""),
        ).strip()
        if not pengirim or not isi_pesan:
            return self._jawab(422, {"status": "sender/message kosong"})
        if not is_valid_number(pengirim):
            return self._jawab(422, {"status": "nomor pengirim tidak valid"})
        if len(isi_pesan) > WEBHOOK_MAX_MESSAGE_CHARS:
            return self._jawab(413, {"status": "pesan terlalu panjang"})
        nama = re.sub(
            r"[\x00-\x1f\x7f]", "",
            str(data.get("name") or ""),
        ).strip()[:120]
        inboxid = str(data.get("inboxid") or "").strip()
        if len(inboxid) > 128 or not re.fullmatch(r"[A-Za-z0-9._:-]*", inboxid):
            return self._jawab(422, {"status": "inboxid tidak valid"})

        # Balasan AI bisa memakan detik, jadi jawab webhook segera lalu kerja
        # di latar belakang — Fonnte butuh 200 cepat agar tidak mengirim ulang.
        if not _WEBHOOK_WORKERS.acquire(blocking=False):
            return self._jawab(503, {"status": "layanan sedang sibuk"})

        def _process():
            try:
                proses_balasan(pengirim, isi_pesan, nama, inboxid)
            except Exception:
                log.exception("Worker webhook WhatsApp gagal.")
            finally:
                _WEBHOOK_WORKERS.release()

        worker = threading.Thread(
            target=_process,
            daemon=True,
        )
        try:
            worker.start()
        except RuntimeError:
            _WEBHOOK_WORKERS.release()
            log.exception("Tidak dapat memulai worker webhook.")
            return self._jawab(503, {"status": "worker tidak tersedia"})
        return self._jawab(200, {"status": "diterima"})

    def log_message(self, format, *args):  # diam, jangan banjiri konsol Streamlit
        pass


def _webhook_rate_allowed(remote_ip: str, now: float | None = None) -> bool:
    """Bounded per-IP request cap to reduce bursts against the webhook."""
    timestamp = datetime.datetime.now().timestamp() if now is None else now
    with _WEBHOOK_RATE_LOCK:
        recent = [t for t in _WEBHOOK_RATE.get(remote_ip, [])
                  if timestamp - t < 60]
        if len(recent) >= 120:
            _WEBHOOK_RATE[remote_ip] = recent
            return False
        recent.append(timestamp)
        _WEBHOOK_RATE[remote_ip] = recent
        if len(_WEBHOOK_RATE) > 256:
            oldest = min(_WEBHOOK_RATE, key=lambda ip: _WEBHOOK_RATE[ip][-1])
            if oldest != remote_ip:
                _WEBHOOK_RATE.pop(oldest, None)
        return True


_WEBHOOK = {"server": None, "thread": None, "error": "", "host": "", "port": 0}


def webhook_berjalan() -> bool:
    return bool(_WEBHOOK["server"] is not None)


def mulai_webhook_server() -> dict:
    """Nyalakan penerima webhook sekali saja (idempoten lintas rerun Streamlit)."""
    cfg = _wa_cfg()
    if _WEBHOOK["server"] is not None:
        return {"aktif": True, "url": f"http://{_WEBHOOK['host']}:{_WEBHOOK['port']}{cfg['webhook_path']}"}
    if not cfg["webhook_aktif"]:
        return {"aktif": False, "url": "", "info": "WA_WEBHOOK_ENABLED=false"}
    if not cfg["webhook_token"]:
        return {"aktif": False, "url": "", "info": "WA_WEBHOOK_TOKEN belum diisi"}
    try:
        server = ThreadingHTTPServer((cfg["webhook_host"], cfg["webhook_port"]),
                                     _WebhookHandler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True, name="wa-webhook").start()
        host, port = server.server_address[:2]
        _WEBHOOK.update(server=server, host=host, port=port,
                        error="")
        log.info("Webhook asisten aktif di %s:%s%s", host, port, cfg["webhook_path"])
        return {"aktif": True, "url": f"http://{host}:{port}{cfg['webhook_path']}"}
    except Exception as err:  # port terpakai / host ditolak
        _WEBHOOK["error"] = str(err)
        log.warning("Gagal menjalankan webhook: %s", err)
        return {"aktif": False, "url": "", "info": str(err)}


# ---------------------------------------------------------------------------
# Pengingat harian otomatis (thread latar belakang, UI tidak terganggu)
# ---------------------------------------------------------------------------

PENGINGAT_TEMA = (
    "jalan kaki pagi 30 menit",
    "sarapan tinggi serat dan rendah garam",
    "ikuti anjuran dokter terkait asupan cairan",
    "tidur cukup dan relaksasi napas dalam",
    "batasi gorengan, rokok, dan minuman manis",
    "peregangan ringan dan cek tekanan darah",
)

_PENGINGAT = {"thread": None, "terakhir": "", "siklus": 0, "error": ""}


def _pengingat_statis(nama: str, rencana: str) -> str:
    """Pengingat cadangan tanpa AI, isinya berganti mengikuti hari."""
    hari = datetime.date.today().timetuple().tm_yday
    tema = PENGINGAT_TEMA[hari % len(PENGINGAT_TEMA)]
    butir = next((b.strip("-* ") for b in (rencana or "").splitlines()
                  if b.strip()), "")
    tambahan = f" (dari rencana Anda: {butir})" if butir else ""
    return (
        f"Selamat pagi {_sapaan(nama)}! Jangan lupa {tema}{tambahan} untuk "
        "menjaga kesehatan jantung Anda. Balas chat ini jika butuh bantuan."
    )


def kirim_pengingat_harian(now: datetime.datetime | None = None,
                           paksakan: bool = False,
                           target_no_wa: str = "") -> list[dict]:
    """Kirim pengingat yang sudah jatuh tempo hari ini ke tiap pasien aktif.

    Dedupe memakai tabel pengingat_log (no_wa, tanggal, jenis) sehingga satu
    pasien hanya dapat satu pengingat harian walaupun fungsi ini dipanggil
    berulang kali oleh thread. Bisa dipanggil manual (paksakan=True) untuk uji,
    dan dipersempit ke satu nomor lewat target_no_wa.
    """
    sekarang = now or datetime.datetime.now()
    tanggal = sekarang.strftime("%Y-%m-%d")
    if db_store is None or not is_configured():
        return []
    target_saya = (target_no_wa or "").strip()
    keluar = []
    for rencana in db_store.daftar_pola_hidup(aktif_only=not bool(target_no_wa)):
        no_wa = rencana.get("no_wa") or ""
        if not no_wa:
            continue
        if target_saya and normalize_number(no_wa) != normalize_number(target_no_wa):
            continue
        jam = (rencana.get("jam_pengingat") or "07:00").strip()
        try:
            jam_dt = datetime.datetime.strptime(f"{tanggal} {jam}", "%Y-%m-%d %H:%M")
        except ValueError:
            jam_dt = sekarang.replace(hour=7, minute=0, second=0, microsecond=0)
        if not paksakan and sekarang < jam_dt:
            continue
        # Hormati pilihan hari pengingat (0=Senin..6=Minggu). Rencana lama tanpa
        # kolom 'hari' dianggap setiap hari, sehingga perilaku tidak berubah.
        if not paksakan:
            hari_aktif = db_store.parse_hari(rencana.get("hari"))
            if sekarang.weekday() not in hari_aktif:
                continue
        if not db_store.klaim_pengingat(no_wa, tanggal, "harian"):
            continue

        profil = db_store.profil_pasien_wa(no_wa)
        nama = rencana.get("nama") or (profil or {}).get("nama") or ""
        isi = None
        if ai_router is not None:
            try:
                isi = ai_router.isi_pengingat_harian(rencana.get("rencana") or "",
                                                    profil, nama)
            except Exception as err:  # noqa: BLE001
                log.warning("pengingat AI error: %s", err)
        isi = format_untuk_wa(isi or _pengingat_statis(nama, rencana.get("rencana") or ""))
        ok, info = kirim_wa(no_wa, isi)
        db_store.catat_pengingat(no_wa, tanggal, "harian", ok)
        keluar.append({"no_wa": no_wa, "nama": nama, "sukses": ok, "info": info,
                     "pesan": isi})
        log.info("pengingat harian ke %s ok=%s", no_wa, ok)
    return keluar


def _loop_pengingat(jeda_detik: int) -> None:
    """Isi thread daemon: periksa jadwal pengingat berkala."""
    while True:
        try:
            _PENGINGAT["terakhir"] = datetime.datetime.now().isoformat(timespec="seconds")
            _PENGINGAT["siklus"] += 1
            kirim_pengingat_harian()
            _PENGINGAT["error"] = ""
        except Exception as err:  # noqa: BLE001
            _PENGINGAT["error"] = str(err)
            log.warning("loop pengingat error: %s", err)
        threading.Event().wait(jeda_detik)


def mulai_thread_pengingat() -> dict:
    """Nyalakan scheduler pengingat sekali per proses (idempoten lintas rerun)."""
    cfg = _wa_cfg()
    if _PENGINGAT["thread"] is not None and _PENGINGAT["thread"].is_alive():
        return {"aktif": True, "siklus": _PENGINGAT["siklus"],
                "terakhir": _PENGINGAT["terakhir"], "jeda_menit": cfg["pengingat_jeda_menit"]}
    if not cfg["pengingat_aktif"]:
        return {"aktif": False, "info": "WA_REMINDER_ENABLED=false"}
    if not is_configured():
        return {"aktif": False, "info": "gateway WhatsApp belum dikonfigurasi"}
    jeda = max(1, cfg["pengingat_jeda_menit"]) * 60
    t = threading.Thread(target=_loop_pengingat, args=(jeda,), daemon=True,
                        name="wa-pengingat")
    t.start()
    _PENGINGAT["thread"] = t
    log.info("Thread pengingat harian aktif (jeda %s menit)", cfg["pengingat_jeda_menit"])
    return {"aktif": True, "siklus": _PENGINGAT["siklus"],
            "terakhir": _PENGINGAT["terakhir"], "jeda_menit": cfg["pengingat_jeda_menit"]}


def status_asisten() -> dict:
    """Ringkasan kesehatan asisten WhatsApp untuk ditampilkan di UI."""
    cfg = _wa_cfg()
    return {
        "gateway": diagnose(),
        "webhook_aktif": webhook_berjalan(),
        "webhook_url": (f"http://{_WEBHOOK['host']}:{_WEBHOOK['port']}{cfg['webhook_path']}"
                        if _WEBHOOK["server"] else ""),
        "webhook_token_diisi": bool(cfg["webhook_token"]),
        "webhook_error": _WEBHOOK["error"],
        "pengingat_thread": bool(_PENGINGAT["thread"] and _PENGINGAT["thread"].is_alive()),
        "pengingat_siklus": _PENGINGAT["siklus"],
        "pengingat_terakhir": _PENGINGAT["terakhir"],
        "pengingat_error": _PENGINGAT["error"],
        "rencana_aktif": len(db_store.daftar_pola_hidup()) if db_store else 0,
        "inbox_tertunda": len(db_store.ambil_wa_inbox(hanya_baru=True)) if db_store else 0,
        "maks_karakter": cfg["maks_karakter"],
    }
