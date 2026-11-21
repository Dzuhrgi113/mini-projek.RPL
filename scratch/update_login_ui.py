# -*- coding: utf-8 -*-
import os

app_path = r"c:\Projek DataSet\app.py"
with open(app_path, "r", encoding="utf-8") as f:
    content = f.read()

start_marker = '# Penanganan Layar Login (Jika belum terautentikasi)\n# ---------------------------------------------------------------------------\nif "user" not in st.session_state:'
end_marker = '    st.stop()\n\n# ---------------------------------------------------------------------------\n# Loader artefak & Model'

assert start_marker in content, "start_marker not found!"
assert end_marker in content, "end_marker not found!"

new_login_code = '''# Penanganan Layar Login (Jika belum terautentikasi)
# ---------------------------------------------------------------------------
if "user" not in st.session_state:
    login_url = generate_google_auth_url() if HAS_GOOGLE_AUTH else "#"

    # Helper untuk memuat aset base64
    def _get_asset_b64(fname):
        fp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", fname)
        if os.path.exists(fp):
            with open(fp, "rb") as fh:
                return base64.b64encode(fh.read()).decode("utf-8")
        return ""

    illus_b64 = _get_asset_b64("heart_ai_illustration.png")
    icon_b64 = _get_asset_b64("medical_heart_icon.png")

    # CSS Khusus Layar Login Modern Medis
    st.markdown("""
    <style>
    /* Latar Belakang Biru Lembut Bernuansa Medis Terpercaya */
    .stApp {
      background: linear-gradient(135deg, #e4f3fd 0%, #edf7ff 45%, #dff2fe 100%) !important;
      background-attachment: fixed !important;
    }
    [data-testid="stSidebar"] { display: none !important; }
    header[data-testid="stHeader"] { background: transparent !important; }
    .block-container {
      max-width: 1160px !important;
      padding-top: 2.2rem !important;
      padding-bottom: 2.5rem !important;
    }

    /* Input Minimalis dengan Sudut Membulat */
    div[data-testid="stTextInput"] input {
      border-radius: 12px !important;
      border: 1.5px solid #dbe3eb !important;
      padding: 11px 14px !important;
      font-size: 0.92rem !important;
      background: #ffffff !important;
      color: #0f172a !important;
      transition: all 0.2s ease !important;
    }
    div[data-testid="stTextInput"] input:focus {
      border-color: #0a7295 !important;
      box-shadow: 0 0 0 3px rgba(10, 114, 149, 0.15) !important;
    }
    div[data-testid="stTextInput"] label p {
      font-size: 0.88rem !important;
      font-weight: 600 !important;
      color: #1e293b !important;
      margin-bottom: 5px !important;
    }

    /* Tombol Utama Soft Teal */
    div.stButton > button[kind="primary"], div.stFormSubmitButton > button[kind="primary"] {
      background-color: #0a7295 !important;
      background: #0a7295 !important;
      color: #ffffff !important;
      border-radius: 26px !important;
      border: none !important;
      padding: 10px 24px !important;
      font-weight: 600 !important;
      font-size: 1rem !important;
      box-shadow: 0 4px 14px rgba(10, 114, 149, 0.28) !important;
      transition: all 0.2s ease !important;
      height: 46px !important;
      letter-spacing: 0.2px !important;
    }
    div.stButton > button[kind="primary"]:hover, div.stFormSubmitButton > button[kind="primary"]:hover {
      background-color: #085f7c !important;
      background: #085f7c !important;
      box-shadow: 0 6px 18px rgba(10, 114, 149, 0.38) !important;
      transform: translateY(-1px) !important;
    }

    /* Tombol Sekunder Outline */
    div.stButton > button[kind="secondary"] {
      border-radius: 20px !important;
      border: 1px solid #cbd5e1 !important;
      background: #ffffff !important;
      color: #334155 !important;
      font-weight: 600 !important;
      font-size: 0.84rem !important;
      height: 38px !important;
      transition: all 0.2s ease !important;
    }
    div.stButton > button[kind="secondary"]:hover {
      border-color: #0a7295 !important;
      color: #0a7295 !important;
      background: #f8fafc !important;
    }

    /* Tombol Google OAuth Modern */
    .google-login-btn-modern {
      display: flex !important;
      align-items: center !important;
      justify-content: center !important;
      gap: 12px !important;
      width: 100% !important;
      background: #ffffff !important;
      color: #1e293b !important;
      border: 1.5px solid #d0d7de !important;
      border-radius: 26px !important;
      padding: 10px 20px !important;
      font-size: 0.94rem !important;
      font-weight: 600 !important;
      text-decoration: none !important;
      box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04) !important;
      transition: all 0.2s ease !important;
      box-sizing: border-box !important;
      height: 46px !important;
    }
    .google-login-btn-modern:hover {
      background: #f8fafc !important;
      border-color: #0a7295 !important;
      color: #0a7295 !important;
      box-shadow: 0 4px 12px rgba(10, 114, 149, 0.15) !important;
      transform: translateY(-1px) !important;
    }

    /* Kartu Putih Bersih dengan Sudut Membulat */
    .modern-white-card {
      background: #ffffff;
      border-radius: 28px;
      box-shadow: 0 20px 50px -12px rgba(12, 49, 80, 0.12), 0 4px 16px rgba(0, 0, 0, 0.03);
      border: 1px solid rgba(226, 232, 240, 0.85);
      padding: 34px 32px 28px;
      margin: 0 auto;
      max-width: 450px;
    }

    /* Checkbox Medis */
    div[data-testid="stCheckbox"] label span {
      font-size: 0.86rem !important;
      color: #475569 !important;
      font-weight: 500 !important;
    }
    div[data-testid="stCheckbox"] div[role="checkbox"][aria-checked="true"] {
      background-color: #0a7295 !important;
      border-color: #0a7295 !important;
    }

    /* Animasi Halus */
    .fade-in-up {
      animation: fadeInUp 0.6s cubic-bezier(0.16, 1, 0.3, 1);
    }
    </style>
    """, unsafe_allow_html=True)

    # Inisialisasi status mode autentikasi (login / register)
    if "auth_mode" not in st.session_state:
        st.session_state["auth_mode"] = "login"

    # Layout Split 2 Kolom (Kiri: Ilustrasi & Tipografi, Kanan: Formulir Kartu Putih)
    col_hero, col_spacer, col_card = st.columns([1.15, 0.08, 1.0])

    with col_hero:
        # Ilustrasi Vektor Jantung AI Modern
        if illus_b64:
            illus_markup = f'<img src="data:image/png;base64,{illus_b64}" alt="AI Heart Illustration" style="max-width:400px;width:100%;height:auto;border-radius:24px;filter:drop-shadow(0 12px 28px rgba(10,114,149,0.12));margin-bottom:18px;display:block;" />'
        else:
            illus_markup = """
            <div style="background: radial-gradient(circle, #e0f2fe 0%, #bae6fd 100%); border-radius: 24px; padding: 40px; text-align: center; margin-bottom: 20px;">
              <svg width="120" height="120" viewBox="0 0 24 24" fill="none" stroke="#0a7295" stroke-width="1.8">
                <path d="M12 21.35l-1.45-1.32C5.4 15.36 2 12.28 2 8.5 2 5.42 4.42 3 7.5 3c1.74 0 3.41.81 4.5 2.09C13.09 3.81 14.76 3 16.5 3 19.58 3 22 5.42 22 8.5c0 3.78-3.4 6.86-8.55 11.54L12 21.35z"/>
              </svg>
            </div>
            """

        st.markdown(f"""
        <div class="fade-in-up" style="padding: 10px 10px 20px 6px;">
          {illus_markup}
          <h1 style="font-size: 2.35rem; font-weight: 800; color: #0c3150; line-height: 1.2; letter-spacing: -0.6px; margin: 16px 0 12px; font-family: 'Inter', -apple-system, sans-serif;">
            Deteksi Dini,<br>Lindungi Jantung Anda
          </h1>
          <p style="font-size: 1.05rem; color: #435b75; line-height: 1.55; margin-bottom: 24px; max-width: 440px;">
            Sistem Cerdas Analisis Risiko Jantung berbasis Predictive &amp; Generative AI.
          </p>
          <div style="display:flex; flex-wrap:wrap; gap:8px; align-items:center;">
            <span style="background:rgba(255,255,255,0.85); border:1px solid rgba(12,49,80,0.12); border-radius:20px; padding:4px 12px; font-size:0.75rem; font-weight:600; color:#1e3a5f;">🔒 Enkripsi TLS 256-bit</span>
            <span style="background:rgba(255,255,255,0.85); border:1px solid rgba(12,49,80,0.12); border-radius:20px; padding:4px 12px; font-size:0.75rem; font-weight:600; color:#1e3a5f;">🏥 Standar HIPAA</span>
            <span style="background:rgba(255,255,255,0.85); border:1px solid rgba(12,49,80,0.12); border-radius:20px; padding:4px 12px; font-size:0.75rem; font-weight:600; color:#1e3a5f;">🇮🇩 UU PDP No. 27/2022</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

    with col_card:
        # Header Logo Medis di Dalam Kartu
        if icon_b64:
            icon_markup = f'<img src="data:image/png;base64,{icon_b64}" alt="Heart AI Logo" style="height:36px;width:auto;" />'
        else:
            icon_markup = """
            <svg width="34" height="34" viewBox="0 0 24 24" fill="#0a7295">
              <path d="M12 21.35l-1.45-1.32C5.4 15.36 2 12.28 2 8.5 2 5.42 4.42 3 7.5 3c1.74 0 3.41.81 4.5 2.09C13.09 3.81 14.76 3 16.5 3 19.58 3 22 5.42 22 8.5c0 3.78-3.4 6.86-8.55 11.54L12 21.35z"/>
            </svg>
            """

        # Tampilan 1: Mode Masuk (Login)
        if st.session_state["auth_mode"] == "login":
            st.markdown(f"""
            <div class="fade-in-up modern-white-card">
              <div style="display:flex; align-items:center; justify-content:center; gap:10px; margin-bottom:16px;">
                {icon_markup}
                <div style="font-size:0.95rem; font-weight:700; color:#0c3150; line-height:1.2; text-align:left;">
                  Sistem Cerdas<br><span style="font-weight:800; color:#0a7295;">Deteksi Jantung</span>
                </div>
              </div>
              <div style="font-size:1.65rem; font-weight:800; color:#0c3150; text-align:center; margin-bottom:4px; letter-spacing:-0.4px;">
                Selamat Datang
              </div>
              <div style="font-size:0.88rem; color:#64748b; text-align:center; margin-bottom:20px;">
                Masuk ke akun Anda untuk memulai analisis
              </div>
            </div>
            """, unsafe_allow_html=True)

            with st.form("form_login_manual", clear_on_submit=False):
                login_email = st.text_input("Email atau Username", placeholder="[ Masukkan email Anda ]")
                login_pass = st.text_input("Kata Sandi", type="password", placeholder="••••••••••••")

                c_chk, c_fgt = st.columns([1.1, 1.0])
                with c_chk:
                    remember_me = st.checkbox("Ingat Saya", value=True)
                with c_fgt:
                    st.markdown("""
                    <div style="text-align:right; padding-top:6px;">
                      <a href="#bantuan-lupa-sandi" style="color:#0a7295; font-size:0.84rem; font-weight:600; text-decoration:none;">Lupa Kata Sandi?</a>
                    </div>
                    """, unsafe_allow_html=True)

                btn_submit_login = st.form_submit_button("Masuk", type="primary", use_container_width=True)

                if btn_submit_login:
                    if login_email.strip():
                        if auth_manager:
                            user_obj, err_msg = auth_manager.authenticate_user(login_email.strip(), login_pass)
                            if err_msg:
                                st.error(err_msg)
                            else:
                                st.session_state["user"] = {
                                    "id": user_obj.get("id", f"usr-{abs(hash(login_email)) % 100000}"),
                                    "email": user_obj.get("email", login_email.strip() if "@" in login_email else f"{login_email.strip()}@klinik.id"),
                                    "name": user_obj.get("name", login_email.strip().title()),
                                    "picture": user_obj.get("picture", f"https://api.dicebear.com/7.x/avataaars/svg?seed={login_email.strip()}")
                                }
                                st.success(f"Selamat datang, {st.session_state['user']['name']}!")
                                st.rerun()
                        else:
                            uname = login_email.split("@")[0].replace(".", " ").title() if "@" in login_email else login_email.strip().title()
                            st.session_state["user"] = {
                                "id": f"usr-{abs(hash(login_email)) % 100000}",
                                "email": login_email.strip() if "@" in login_email else f"{login_email.strip()}@klinik.id",
                                "name": uname,
                                "picture": f"https://api.dicebear.com/7.x/avataaars/svg?seed={uname}"
                            }
                            st.success(f"Selamat datang, {uname}!")
                            st.rerun()
                    else:
                        st.error("Silakan masukkan email atau username Anda.")

            # Pembatas "atau"
            st.markdown("""
            <div style="display:flex; align-items:center; text-align:center; margin:14px 0 12px; color:#64748b; font-size:0.84rem; font-weight:500;">
              <span style="flex:1; border-bottom:1px solid #e2e8f0;"></span>
              <span style="padding:0 12px; color:#94a3b8;">atau</span>
              <span style="flex:1; border-bottom:1px solid #e2e8f0;"></span>
            </div>
            """, unsafe_allow_html=True)

            # Tombol SSO Google
            if HAS_GOOGLE_AUTH:
                st.markdown(f"""
                <a href="{login_url}" class="google-login-btn-modern" target="_self">
                  <svg width="18" height="18" viewBox="0 0 48 48">
                    <path fill="#EA4335" d="M24 9.5c3.54 0 6.71 1.22 9.21 3.6l6.85-6.85C35.9 2.38 30.47 0 24 0 14.62 0 6.51 5.38 2.56 13.22l7.98 6.19C12.43 13.72 17.74 9.5 24 9.5z"/>
                    <path fill="#4285F4" d="M46.98 24.55c0-1.57-.15-3.09-.38-4.55H24v9.02h12.94c-.58 2.96-2.26 5.48-4.78 7.18l7.73 6c4.51-4.18 7.09-10.36 7.09-17.65z"/>
                    <path fill="#FBBC05" d="M10.53 28.59c-.48-1.45-.76-2.99-.76-4.59s.27-3.14.76-4.59l-7.98-6.19C.92 16.46 0 20.12 0 24c0 3.88.92 7.54 2.56 10.78l7.97-6.19z"/>
                    <path fill="#34A853" d="M24 48c6.48 0 11.93-2.13 15.89-5.81l-7.73-6c-2.15 1.45-4.92 2.3-8.16 2.3-6.26 0-11.57-4.22-13.47-9.91l-7.98 6.19C6.51 42.62 14.62 48 24 48z"/>
                  </svg>
                  <span>Lanjutkan dengan Google</span>
                </a>
                """, unsafe_allow_html=True)
            else:
                st.caption("ℹ️ Kredensial Google OAuth dapat diatur di `.env`.")

            # Footer: Belum punya akun? Daftar Sekarang
            c_f1, c_f2 = st.columns([1.1, 1.0])
            with c_f1:
                st.markdown("<p style='font-size:0.86rem; color:#64748b; margin-top:8px;'>Belum punya akun?</p>", unsafe_allow_html=True)
            with c_f2:
                if st.button("Daftar Sekarang", key="btn_to_register", use_container_width=True):
                    st.session_state["auth_mode"] = "register"
                    st.rerun()

            # Akses Cepat Demo & Tamu untuk Evaluasi Cepat
            st.markdown("<div style='margin-top:12px;'></div>", unsafe_allow_html=True)
            c_d1, c_d2 = st.columns(2)
            with c_d1:
                if st.button("⚡ Pasien Demo", key="btn_quick_demo", use_container_width=True):
                    st.session_state["user"] = {
                        "id": "demo-12345",
                        "email": "pasien.jantung@gmail.com",
                        "name": "Budi Santoso",
                        "picture": "https://api.dicebear.com/7.x/avataaars/svg?seed=Budi"
                    }
                    st.rerun()
            with c_d2:
                if st.button("👁️ Mode Tamu", key="btn_quick_guest", use_container_width=True):
                    st.session_state["user"] = {
                        "id": "guest",
                        "email": "tamu@klinik.id",
                        "name": "Tamu",
                        "picture": ""
                    }
                    st.rerun()

        # Tampilan 2: Mode Pendaftaran (Register)
        elif st.session_state["auth_mode"] == "register":
            st.markdown(f"""
            <div class="fade-in-up modern-white-card">
              <div style="display:flex; align-items:center; justify-content:center; gap:10px; margin-bottom:16px;">
                {icon_markup}
                <div style="font-size:0.95rem; font-weight:700; color:#0c3150; line-height:1.2; text-align:left;">
                  Sistem Cerdas<br><span style="font-weight:800; color:#0a7295;">Deteksi Jantung</span>
                </div>
              </div>
              <div style="font-size:1.65rem; font-weight:800; color:#0c3150; text-align:center; margin-bottom:4px; letter-spacing:-0.4px;">
                Daftar Akun Baru
              </div>
              <div style="font-size:0.88rem; color:#64748b; text-align:center; margin-bottom:20px;">
                Mulai skrining dan analisis kardiovaskular cerdas
              </div>
            </div>
            """, unsafe_allow_html=True)

            with st.form("form_register_modern", clear_on_submit=False):
                reg_name = st.text_input("Nama Lengkap", placeholder="dr. Ahmad Dahlan / Siti Rahma")
                reg_email = st.text_input("Alamat Email", placeholder="nama@email.com")
                c_p1, c_p2 = st.columns(2)
                with c_p1:
                    reg_p1 = st.text_input("Kata Sandi", type="password", placeholder="Min. 6 karakter")
                with c_p2:
                    reg_p2 = st.text_input("Ulangi Sandi", type="password", placeholder="Konfirmasi sandi")

                agree_terms = st.checkbox("Saya menyetujui Kebijakan Privasi Data Medis", value=True)
                btn_reg = st.form_submit_button("Daftar Akun Baru", type="primary", use_container_width=True)

                if btn_reg:
                    if not reg_name.strip() or not reg_email.strip() or not reg_p1:
                        st.error("Harap lengkapi semua kolom pendaftaran.")
                    elif "@" not in reg_email:
                        st.error("Format alamat email tidak valid.")
                    elif reg_p1 != reg_p2:
                        st.error("Konfirmasi kata sandi tidak cocok.")
                    elif len(reg_p1) < 6:
                        st.error("Kata sandi minimal harus 6 karakter.")
                    elif not agree_terms:
                        st.warning("Anda harus menyetujui Kebijakan Privasi untuk mendaftar.")
                    else:
                        if auth_manager:
                            user_obj, err_msg = auth_manager.register_user(reg_name.strip(), reg_email.strip(), reg_p1)
                            if err_msg:
                                st.error(err_msg)
                            else:
                                st.session_state["user"] = {
                                    "id": user_obj["id"],
                                    "email": user_obj["email"],
                                    "name": user_obj["name"],
                                    "picture": user_obj["picture"]
                                }
                                st.success(f"Akun berhasil dibuat! Selamat datang, {reg_name}!")
                                st.rerun()
                        else:
                            st.session_state["user"] = {
                                "id": f"reg-{abs(hash(reg_email)) % 100000}",
                                "email": reg_email.strip(),
                                "name": reg_name.strip(),
                                "picture": f"https://api.dicebear.com/7.x/avataaars/svg?seed={reg_name.strip()}"
                            }
                            st.success(f"Akun berhasil dibuat! Selamat datang, {reg_name}!")
                            st.rerun()

            c_b1, c_b2 = st.columns([1.1, 1.0])
            with c_b1:
                st.markdown("<p style='font-size:0.86rem; color:#64748b; margin-top:8px;'>Sudah punya akun?</p>", unsafe_allow_html=True)
            with c_b2:
                if st.button("Masuk Sekarang", key="btn_to_login_view", use_container_width=True):
                    st.session_state["auth_mode"] = "login"
                    st.rerun()

        # Fitur Pemulihan Akun (Lupa Kata Sandi)
        st.markdown("<div id='bantuan-lupa-sandi'></div>", unsafe_allow_html=True)
        with st.expander("🔑 Lupa Kata Sandi? Pulihkan Akun", expanded=("last_reset_res" in st.session_state)):
            st.markdown("<small style='color: #64748b;'>Masukkan alamat email terdaftar untuk menerima tautan pemulihan kata sandi (aktif 30 menit).</small>", unsafe_allow_html=True)
            reset_email = st.text_input("Email Terdaftar", placeholder="nama@email.com", key="reset_email_input_modern")
            if st.button("Kirim Tautan Pemulihan", key="btn_send_reset_modern", use_container_width=True):
                if reset_email.strip() and "@" in reset_email:
                    clean_reset_email = reset_email.strip().lower()
                    with st.spinner("Memproses pembuatan tautan pemulihan..."):
                        if auth_manager:
                            res = auth_manager.request_password_reset(clean_reset_email)
                            st.session_state["last_reset_res"] = res
                        else:
                            st.error("Modul autentikasi tidak tersedia.")
                else:
                    st.error("Harap masukkan format email yang valid.")

            if "last_reset_res" in st.session_state:
                res = st.session_state["last_reset_res"]
                status = res.get("status")
                target_email = res.get("email", reset_email)
                reset_url = res.get("reset_url", "")

                if status == "SENT":
                    st.success(f"✅ Tautan instruksi pemulihan berhasil dikirim ke **{target_email}**! Silakan periksa inbox atau spam.")
                    if st.button("Tutup Notifikasi", key="btn_close_sent_mod", use_container_width=True):
                        st.session_state.pop("last_reset_res", None)
                        st.rerun()
                elif status == "SMTP_NOT_CONFIGURED":
                    st.warning("⚠️ **Server Email (SMTP) Belum Dikonfigurasi di file `.env`**")
                    st.markdown(f"""
                    <div style="background: #f0fdf4; border: 1.5px solid #22c55e; border-radius: 12px; padding: 12px 14px; margin: 8px 0 10px;">
                      <div style="color: #15803d; font-weight: 700; font-size: 0.85rem; margin-bottom: 4px;">
                        🔑 Tautan Pemulihan Langsung Siap Digunakan:
                      </div>
                      <div style="background: #ffffff; padding: 8px 10px; border-radius: 6px; border: 1px solid #bbf7d0; word-break: break-all; font-family: monospace; font-size: 0.80rem; color: #1e293b;">
                        {reset_url}
                      </div>
                    </div>
                    """, unsafe_allow_html=True)
                    c_br1, c_br2 = st.columns(2)
                    with c_br1:
                        st.link_button("🚀 Buka Halaman Reset", url=reset_url, type="primary", use_container_width=True)
                    with c_br2:
                        if st.button("Tutup Notifikasi", key="btn_close_not_cfg_mod", use_container_width=True):
                            st.session_state.pop("last_reset_res", None)
                            st.rerun()
                else:
                    st.error(f"❌ Pengiriman email gagal: {res.get('message', 'Terjadi kesalahan')}")
                    st.code(reset_url, language="text")
                    if st.button("Tutup Notifikasi", key="btn_close_err_mod", use_container_width=True):
                        st.session_state.pop("last_reset_res", None)
                        st.rerun()

        # Kebijakan Privasi & Syarat Ketentuan Layanan
        with st.expander("📜 Kebijakan Privasi & Syarat Ketentuan Layanan"):
            st.markdown("""
            **Kebijakan Privasi Data Medis:**
            - Seluruh parameter pemeriksaan laboratorium yang diinputkan tidak disimpan permanen atau dibagikan ke pihak ketiga komersial.
            - Pemrosesan data sepenuhnya mengacu pada UU Perlindungan Data Pribadi (UU No. 27 Tahun 2022) dan standar keamanan informasi medis.
            
            **Syarat & Ketentuan Layanan:**
            - Aplikasi **Sistem Cerdas Deteksi Jantung** berfungsi sebagai instrumen skrining dini dan media edukasi kesehatan kardiovaskular.
            - Hasil estimasi risiko dari model Predictive AI dan saran Generative AI **BUKAN merupakan diagnosis medis final** dan tidak menggantikan konsultasi langsung dengan dokter spesialis jantung atau tenaga medis profesional.
            """)

    st.stop()
'''

pos_start = content.index(start_marker)
pos_end = content.index(end_marker) + len('    st.stop()')

new_content = content[:pos_start] + new_login_code + content[pos_end:]

with open(app_path, "w", encoding="utf-8") as f:
    f.write(new_content)

print("Update completed successfully!")

