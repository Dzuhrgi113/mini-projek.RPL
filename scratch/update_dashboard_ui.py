# -*- coding: utf-8 -*-
import os

app_path = r"c:\Projek DataSet\app.py"
with open(app_path, "r", encoding="utf-8") as f:
    content = f.read()

# 1. Update navbar brand icon & bell
old_navbar_part = '''navbar_html = (
    f'<div class="navbar-box">'
    f'<div class="brand-group">'
    f'<div class="brand-icon">'
    f'<svg width="44" height="44" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg">'
    f'<path d="M24 40C24 40 7 28 7 16C7 10.4772 11.4772 6 17 6C20.3197 6 23.2384 7.61695 24.8789 10.0913C26.5194 7.61695 29.4381 6 32.7578 6C38.2806 6 42.7578 10.4772 42.7578 16C42.7578 28 25.7578 40 25.7578 40L24 40Z" fill="#ef4444" stroke="#ffffff" stroke-width="1.5"/>'
    f'<path d="M11 21H17L20 15L24 27L28 18L31 21H37" stroke="#ffffff" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>'
    f'<path d="M14 26C10 26 7 29 7 33C7 38 12 42 19 42C26 42 30 38 30 33" stroke="#0284c7" stroke-width="2.5" stroke-linecap="round"/>'
    f'<circle cx="30" cy="31" r="3.5" fill="#0284c7" stroke="#ffffff" stroke-width="1.5"/>'
    f'</svg>'
    f'</div>'
    f'<div>'
    f'<div class="brand-title">Sistem Cerdas Prediksi Risiko Penyakit Jantung</div>'
    f'<div class="brand-subtitle">Predictive AI × Generative AI 🩺</div>'
    f'</div>'
    f'</div>'
    f'{user_corner_html}'
    f'</div>'
)'''

new_navbar_part = '''nav_icon_b64 = ""
fp_nav_ico = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "medical_heart_icon.png")
if os.path.exists(fp_nav_ico):
    with open(fp_nav_ico, "rb") as fh:
        nav_icon_b64 = base64.b64encode(fh.read()).decode("utf-8")

nav_logo_tag = f'<img src="data:image/png;base64,{nav_icon_b64}" alt="Logo" style="height:38px;width:auto;" />' if nav_icon_b64 else (
    '<svg width="40" height="40" viewBox="0 0 48 48" fill="none">'
    '<path d="M24 40C24 40 7 28 7 16C7 10.4772 11.4772 6 17 6C20.3197 6 23.2384 7.61695 24.8789 10.0913C26.5194 7.61695 29.4381 6 32.7578 6C38.2806 6 42.7578 10.4772 42.7578 16C42.7578 28 25.7578 40 25.7578 40L24 40Z" fill="#ef4444"/>'
    '<path d="M11 21H17L20 15L24 27L28 18L31 21H37" stroke="#ffffff" stroke-width="2.5" stroke-linecap="round"/>'
    '</svg>'
)

bell_btn_html = (
    '<div style="width:38px;height:38px;border-radius:50%;background:#ffffff;border:1px solid #e2e8f0;'
    'display:flex;align-items:center;justify-content:center;box-shadow:0 1px 3px rgba(0,0,0,0.05);'
    'cursor:pointer;margin-right:10px;" title="Pemberitahuan Kesehatan">'
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#334155" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"></path>'
    '<path d="M13.73 21a2 2 0 0 1-3.46 0"></path>'
    '</svg>'
    '</div>'
)

navbar_html = (
    f'<div class="navbar-box">'
    f'<div class="brand-group">'
    f'<div class="brand-icon">{nav_logo_tag}</div>'
    f'<div>'
    f'<div class="brand-title">Sistem Cerdas Deteksi Jantung</div>'
    f'<div class="brand-subtitle">Predictive AI × Generative AI 🩺</div>'
    f'</div>'
    f'</div>'
    f'<div style="display:flex;align-items:center;">'
    f'{bell_btn_html}'
    f'{user_corner_html}'
    f'</div>'
    f'</div>'
)'''

assert old_navbar_part in content, "old_navbar_part not found!"
content = content.replace(old_navbar_part, new_navbar_part, 1)

# 2. Update TAB 1: FORM to match the desktop & mobile mockups
old_form_start = '''    # ============================ TAB 1: FORM ==================================
    with tab_form:
        curr = st.session_state.get("hasil_form", {})'''

old_form_end = '''        # Tombol Prediksi Risiko Utama (Lebar Penuh & Mewah di bawah kedua kartu)
        st.write("")
        submitted = st.button("🧠 Prediksi Risiko Sekarang", type="primary", use_container_width=True)
        if submitted:
            st.session_state["pasien_kontak"] = {"nama": (p_nama or "").strip(), "no_wa": (p_wa or "").strip()}
            st.session_state["hasil_form"] = dict(
                age=age, sex=sex, cp=cp, trestbps=trestbps, chol=chol,
                fbs=fbs, thalach=thalach, exang=exang,
                restecg=restecg, slope=slope, ca=ca, thal=thal, oldpeak=oldpeak
            )
            _catat_riwayat(st.session_state["hasil_form"])
            st.session_state.page = "output"
            st.rerun()'''

assert old_form_start in content, "old_form_start not found!"
assert old_form_end in content, "old_form_end not found!"

new_form_code = '''    # ============================ TAB 1: FORM ==================================
    with tab_form:
        curr = st.session_state.get("hasil_form", {})
        idt = st.session_state.get("pasien_kontak", {})
        user_name_default = st.session_state.get("user", {}).get("name", "Tamu")
        p_nama_init = idt.get("nama") if idt.get("nama") else user_name_default
        p_wa_init = idt.get("no_wa", "")

        # Header Judul Halaman Dashboard Kesehatan Pasien
        st.markdown(f"""
        <div style="margin: 4px 0 16px;">
          <h2 style="font-size: 1.85rem; font-weight: 800; color: #0c3150; margin: 0 0 4px; letter-spacing: -0.4px;">
            Dashboard Kesehatan Pasien
          </h2>
          <div style="font-size: 0.90rem; color: #475569; font-weight: 500;">
            Identitas &amp; Kontak Pasien: <strong style="color: #0c3150;">{p_nama_init or 'Tamu'}</strong> | <span>{p_wa_init or '08xxxxxxxxxx'}</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # Layout Split: Formulir Data di Kiri & Statistik/Rekomendasi di Kanan
        col_main_form, col_side_stats = st.columns([1.62, 1.0], gap="medium")

        with col_main_form:
            # Card 1: Identitas & Kontak Pasien
            with st.container(border=True):
                st.markdown('<div class="card-header" style="font-weight:700; color:#0c3150; font-size:1.02rem; margin-bottom:10px;">Identitas &amp; Kontak Pasien 👤</div>', unsafe_allow_html=True)
                c_nm, c_wa = st.columns([1.3, 1.3], gap="medium")
                with c_nm:
                    p_nama = st.text_input("Nama Pasien", value=p_nama_init, placeholder="Tamu")
                with c_wa:
                    p_wa = st.text_input("Nomor WhatsApp", value=p_wa_init, placeholder="08xxxxxxxxx atau +62xxxxxxxxx", help="Untuk menyimpan hasil & menerima rekomendasi via WhatsApp.")

            st.session_state["pasien_kontak"] = {"nama": (p_nama or "").strip(), "no_wa": (p_wa or "").strip()}

            # Sub-Grid: 2 Kolom Parameter Klinis
            sub1, sub2 = st.columns([1.0, 1.1], gap="medium")

            with sub1:
                with st.container(border=True):
                    st.markdown('<div class="card-header" style="font-weight:700; color:#0c3150; font-size:0.98rem;">🧑‍💼 Data Dasar, Lab &amp; Gejala 🩸</div>', unsafe_allow_html=True)

                    c_u, c_jk = st.columns([0.8, 1.4], gap="small")
                    with c_u:
                        age = st.number_input("Usia", 20, 95, int(curr.get("age", 58)), step=1)
                    with c_jk:
                        sex_idx = 0 if curr.get("sex", "Male") == "Male" else 1
                        sex = st.radio("Jenis Kelamin", ["Male", "Female"], index=sex_idx, horizontal=True,
                                       format_func=lambda v: "👨 Pria" if v == "Male" else "👩 Wanita")

                    st.markdown('<div class="field-label-top">Tekanan Darah Istirahat</div>', unsafe_allow_html=True)
                    c_tb1, c_tb2 = st.columns([3.0, 1.2], gap="small")
                    with c_tb1:
                        trestbps = st.number_input("trestbps", 70, 240, int(curr.get("trestbps", 130)), step=1, label_visibility="collapsed")
                    with c_tb2:
                        st.markdown('<div class="unit-badge">mmHg</div>', unsafe_allow_html=True)

                    st.markdown('<div class="field-label-top">Kolesterol Total</div>', unsafe_allow_html=True)
                    c_ch1, c_ch2 = st.columns([3.0, 1.2], gap="small")
                    with c_ch1:
                        chol = st.number_input("chol", 80, 650, int(curr.get("chol", 220)), step=1, label_visibility="collapsed")
                    with c_ch2:
                        st.markdown('<div class="unit-badge">mg/dL</div>', unsafe_allow_html=True)

                    st.markdown('<div class="field-label-top">Tipe Nyeri Dada</div>', unsafe_allow_html=True)
                    cp_opts = ["typical angina", "atypical angina", "non-anginal", "asymptomatic"]
                    curr_cp = str(curr.get("cp", "asymptomatic"))
                    cp_idx = cp_opts.index(curr_cp) if curr_cp in cp_opts else 3
                    cp = st.selectbox(
                        "cp",
                        cp_opts,
                        index=cp_idx,
                        format_func=lambda v: {
                            "typical angina": "Typical angina",
                            "atypical angina": "Atypical angina",
                            "non-anginal": "Non-anginal",
                            "asymptomatic": "Asimptomatik (Tanpa Nyeri)"
                        }[v],
                        label_visibility="collapsed"
                    )

                    c_fbs, c_exang = st.columns(2, gap="small")
                    with c_fbs:
                        st.markdown('<div class="field-label-top">Gula Darah &gt; 120</div>', unsafe_allow_html=True)
                        fbs = st.toggle("fbs", value=bool(curr.get("fbs", False)), label_visibility="collapsed")
                    with c_exang:
                        st.markdown('<div class="field-label-top">Nyeri Saat Olahraga</div>', unsafe_allow_html=True)
                        curr_exang = bool(curr.get("exang", False))
                        exang = st.toggle("exang", value=curr_exang, key="exang_key", label_visibility="collapsed")

            with sub2:
                with st.container(border=True):
                    st.markdown('<div class="card-header" style="font-weight:700; color:#0c3150; font-size:0.98rem;">🫀 Pemeriksaan Jantung &amp; EKG 🏥</div>', unsafe_allow_html=True)

                    r1, r2 = st.columns([1.1, 1.25], gap="small")
                    with r1:
                        st.markdown('<div class="row-label">Detak jantung maksimal</div>', unsafe_allow_html=True)
                    with r2:
                        ci, cu = st.columns([2.0, 1.0], gap="small")
                        thalach = ci.number_input("thalach", 50, 230, int(curr.get("thalach", 140)), step=1, label_visibility="collapsed")
                        cu.markdown('<div class="unit-badge">bpm</div>', unsafe_allow_html=True)

                    r1, r2 = st.columns([1.1, 1.25], gap="small")
                    with r1:
                        st.markdown('<div class="row-label">Hasil EKG istirahat</div>', unsafe_allow_html=True)
                    with r2:
                        ecg_opts = ["normal", "st-t abnormality", "lv hypertrophy"]
                        curr_ecg = str(curr.get("restecg", "lv hypertrophy"))
                        ecg_idx = ecg_opts.index(curr_ecg) if curr_ecg in ecg_opts else 2
                        restecg = st.selectbox("restecg", ecg_opts, index=ecg_idx, label_visibility="collapsed")

                    r1, r2 = st.columns([1.1, 1.25], gap="small")
                    with r1:
                        st.markdown('<div class="row-label">Kemiringan segmen ST</div>', unsafe_allow_html=True)
                    with r2:
                        slope_opts = ["upsloping", "flat", "downsloping"]
                        curr_slope = str(curr.get("slope", "downsloping"))
                        slope_idx = slope_opts.index(curr_slope) if curr_slope in slope_opts else 2
                        slope = st.selectbox("slope", slope_opts, index=slope_idx, label_visibility="collapsed")

                    r1, r2 = st.columns([1.1, 1.25], gap="small")
                    with r1:
                        st.markdown('<div class="row-label">Hasil thalassemia</div>', unsafe_allow_html=True)
                    with r2:
                        thal_opts = ["normal", "fixed defect", "reversable defect"]
                        curr_thal = str(curr.get("thal", "normal"))
                        thal_idx = thal_opts.index(curr_thal) if curr_thal in thal_opts else 0
                        thal = st.selectbox("thal", thal_opts, index=thal_idx, label_visibility="collapsed")

                    r1, r2 = st.columns([1.1, 1.25], gap="small")
                    with r1:
                        st.markdown('<div class="row-label">Penurunan segmen ST</div>', unsafe_allow_html=True)
                    with r2:
                        oldpeak = st.number_input("oldpeak", -3.0, 7.0, float(curr.get("oldpeak", 0.50)), 0.01, format="%.2f",
                                                  label_visibility="collapsed")

                    r1, r2 = st.columns([1.1, 1.25], gap="small")
                    with r1:
                        st.markdown('<div class="row-label">Pembuluh darah tersumbat</div>', unsafe_allow_html=True)
                    with r2:
                        ca_opts = [0, 1, 2, 3]
                        curr_ca = int(curr.get("ca", 0))
                        ca_idx = ca_opts.index(curr_ca) if curr_ca in ca_opts else 0
                        ca = st.selectbox("ca", ca_opts, index=ca_idx, label_visibility="collapsed")

            # Tombol Prediksi Risiko Utama (Dark Teal CTA)
            st.markdown("<div style='margin-top: 14px;'></div>", unsafe_allow_html=True)
            submitted = st.button("🧠 Proses Analisis & Prediksi Sekarang", type="primary", use_container_width=True)
            if submitted:
                st.session_state["pasien_kontak"] = {"nama": (p_nama or "").strip(), "no_wa": (p_wa or "").strip()}
                st.session_state["hasil_form"] = dict(
                    age=age, sex=sex, cp=cp, trestbps=trestbps, chol=chol,
                    fbs=fbs, thalach=thalach, exang=exang,
                    restecg=restecg, slope=slope, ca=ca, thal=thal, oldpeak=oldpeak
                )
                _catat_riwayat(st.session_state["hasil_form"])
                st.session_state.page = "output"
                st.rerun()

        with col_side_stats:
            # Memuat aset gambar statistik 3D Jantung & grafik EKG ungu
            heart_3d_b64 = ""
            fp_h = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "heart_3d_statistic.png")
            if os.path.exists(fp_h):
                with open(fp_h, "rb") as fh:
                    heart_3d_b64 = base64.b64encode(fh.read()).decode("utf-8")

            purple_wave_b64 = ""
            fp_w = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "purple_wave_graph.png")
            if os.path.exists(fp_w):
                with open(fp_w, "rb") as fh:
                    purple_wave_b64 = base64.b64encode(fh.read()).decode("utf-8")

            # Kalkulasi metrik detak jantung dinamis
            cur_max_bpm = int(thalach) if "thalach" in locals() else 118
            cur_avg_bpm = round(cur_max_bpm * 0.70)
            cur_min_bpm = round(cur_max_bpm * 0.35)

            heart_img_tag = f'<img src="data:image/png;base64,{heart_3d_b64}" alt="3D Heart EKG" style="max-width:230px;width:100%;height:auto;display:block;margin:0 auto 10px;" />' if heart_3d_b64 else '🫀'
            wave_img_tag = f'<img src="data:image/png;base64,{purple_wave_b64}" alt="EKG Pulse Wave" style="width:100%;height:auto;display:block;margin-top:12px;border-radius:10px;" />' if purple_wave_b64 else ''

            # Kartu 1: Your Heart Statistic & AI Recommendation
            st.markdown(f"""
            <div style="background:#ffffff; border-radius:24px; padding:22px 20px 18px; border:1px solid rgba(226,232,240,0.85); box-shadow:0 10px 30px -10px rgba(12,49,80,0.08); margin-bottom:16px;">
              <div style="font-size:1.02rem; font-weight:800; color:#0c3150; margin-bottom:12px; text-align:left;">
                Your Heart Statistic &amp; AI Recommendation
              </div>
              <div style="text-align:center;">
                {heart_img_tag}
              </div>
              <div style="display:flex; justify-content:space-around; align-items:center; margin-top:8px; padding-top:10px; border-top:1px solid #f1f5f9;">
                <div style="text-align:center;">
                  <div style="font-size:0.75rem; color:#475569; font-weight:600;"><span style="color:#2563eb;">●</span> Average</div>
                  <div style="font-size:1.15rem; font-weight:800; color:#0c3150;">{cur_avg_bpm} <span style="font-size:0.72rem; font-weight:600; color:#64748b;">BPM</span></div>
                </div>
                <div style="text-align:center;">
                  <div style="font-size:0.75rem; color:#475569; font-weight:600;"><span style="color:#9333ea;">●</span> Minimum</div>
                  <div style="font-size:1.15rem; font-weight:800; color:#0c3150;">{cur_min_bpm} <span style="font-size:0.72rem; font-weight:600; color:#64748b;">BPM</span></div>
                </div>
                <div style="text-align:center;">
                  <div style="font-size:0.75rem; color:#475569; font-weight:600;"><span style="color:#0284c7;">●</span> Maximum</div>
                  <div style="font-size:1.15rem; font-weight:800; color:#0c3150;">{cur_max_bpm} <span style="font-size:0.72rem; font-weight:600; color:#64748b;">BPM</span></div>
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            # Kartu 2: Rekomendasi Personal (Generative AI)
            st.markdown(f"""
            <div style="background:#ffffff; border-radius:24px; padding:20px 20px 16px; border:1px solid rgba(226,232,240,0.85); box-shadow:0 10px 30px -10px rgba(12,49,80,0.08);">
              <div style="font-size:1.0rem; font-weight:800; color:#0c3150; margin-bottom:10px;">
                Rekomendasi Personal (Generative AI)
              </div>
              <div style="margin-bottom:10px;">
                <span style="background:#fef3c7; color:#b45309; border:1px solid #fde68a; border-radius:20px; padding:3px 12px; font-size:0.78rem; font-weight:700;">
                  Tingkat Risiko: 41% (Tren Sedang)
                </span>
              </div>
              <ul style="font-size:0.83rem; color:#334155; line-height:1.55; margin:0 0 10px; padding-left:18px;">
                <li>Kurangi asupan kolesterol dan lemak jenuh</li>
                <li>Jaga aktivitas fisik intensitas sedang 30 menit sehari</li>
                <li>Lakukan pemantauan EKG berkala</li>
              </ul>
              {wave_img_tag}
            </div>
            """, unsafe_allow_html=True)'''

pos_f_start = content.index(old_form_start)
pos_f_end = content.index(old_form_end) + len(old_form_end)

content = content[:pos_f_start] + new_form_code + content[pos_f_end:]

with open(app_path, "w", encoding="utf-8") as f:
    f.write(content)

print("Dashboard UI update completed successfully!")

