# Import Library
import base64
from pathlib import Path
import time
import streamlit as st
from streamlit_local_storage import LocalStorage
from prediksi import load_semua_komponen, prediksi_pesan

# Set Halaman
st.set_page_config(
    page_title = "GuardRide - Deteksi Penipuan Chat Ojol",
    page_icon  = "🛡️",
    layout     = "wide",
    initial_sidebar_state = "collapsed"
)

THRESHOLD_PENIPUAN = 0.59
BACKGROUND_PATH = Path(__file__).resolve().parent / "assets" / "background.jpg"


@st.cache_data
def _load_background_base64(image_path: str) -> tuple[str, str]:
    path = Path(image_path)
    ext = path.suffix.lstrip(".").lower()
    mime = "jpeg" if ext in ("jpg", "jpeg") else ext
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return mime, encoded


def terapkan_background(image_path: Path, overlay_opacity: float = 0.50) -> None:
    if not image_path.is_file():
        return

    mime, encoded = _load_background_base64(str(image_path))
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: linear-gradient(
                                  rgba(10, 15, 28, {overlay_opacity}),
                                  rgba(10, 15, 28, {overlay_opacity})
                              ),
                              url("data:image/{mime};base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {{
            background: transparent;
        }}
        [data-testid="stHeader"] {{
            background-color: rgba(10, 15, 28, 0.55) !important;
            backdrop-filter: blur(8px);
        }}
        [data-testid="stSidebar"] {{
            background-color: rgba(15, 23, 42, 0.88) !important;
            backdrop-filter: blur(10px);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def halaman_analisis():
    # Load Komponen
    with st.spinner("⏳ Mohon tunggu sebentar, sedang memuat..."):
        model_naive_bayes, model_svm, vectorizer, encoder, stemmer, stop_words = load_semua_komponen()
    
    # Header
    st.title("GuardRide")
    st.subheader("Deteksi Penipuan Chat Ojol")
    st.divider()
    
    # Input Teks
    with st.container(border=True):
        st.subheader("Masukkan Pesan ⤵️")

        def set_teks_contoh(teks):
            st.session_state.input_teks = teks

        teks_input = st.text_area(
            label            = "Teks pesan chat customer:",
            label_visibility = "collapsed",
            placeholder      = ("Masukkan teks pesan customer disini"),
            height           = 25,
            max_chars        = 500,
            help             = "Salin pesan chat customer yang ingin anda analisis.",
            key              = "input_teks",
        )

        # Counter karakter real-time
        jumlah_karakter = len(teks_input)
        st.caption(f"{jumlah_karakter}/500 karakter")

        # Tombol Analisis
        col_btn1, col_btn2, col_btn3 = st.columns([2, 1, 1])

        # CSS Khusus menggunakan key tombol
        st.markdown("""
        <style>
        /* Tombol Penipuan (Merah) */
        div.st-key-btn_penipuan button {
            background-color: #dc3545 !important;
            border-color: #dc3545 !important;
        }
        div.st-key-btn_penipuan button p,
        div.st-key-btn_penipuan button span {
            color: #ffffff !important;
            font-weight: 600 !important;
        }
        div.st-key-btn_penipuan button:hover {
            background-color: #bb2d3b !important;
            border-color: #b02a37 !important;
        }

        /* Tombol Aman (Hijau) */
        div.st-key-btn_aman button {
            background-color: #198754 !important;
            border-color: #198754 !important;
        }
        div.st-key-btn_aman button p,
        div.st-key-btn_aman button span {
            color: #ffffff !important;
            font-weight: 600 !important;
        }
        div.st-key-btn_aman button:hover {
            background-color: #157347 !important;
            border-color: #146c43 !important;
        }
        </style>
        """, unsafe_allow_html=True)

        # Tombol Analisis
        col_btn1, col_btn2, col_btn3 = st.columns([2, 1, 1])

        with col_btn1:
            tombol_analisis = st.button(
                "🔍 Deteksi Sekarang",
                type                = "secondary",
                use_container_width = True,
            )
        with col_btn2:
            st.button(
                "Contoh Teks Penipuan", 
                key                 = "btn_penipuan",
                use_container_width = True,
                on_click            = set_teks_contoh,
                args                = ("Mas kirim kode otp-nya, klo ngga akunnya diblokir",)
            )
        with col_btn3:
            st.button(
                "Contoh Teks Aman", 
                key                 = "btn_aman",
                use_container_width = True,
                on_click            = set_teks_contoh,
                args                = ("Sudah sampai mana pak, saya nanti tunggu didepan rumah",)
            )

    # Proses & Tampilkan Hasil
    st.divider()
    st.subheader("Hasil Analisis")

    if tombol_analisis:
        if not teks_input.strip():
            st.warning("⚠️ Silakan masukkan teks pesan terlebih dahulu.")
        else:
            with st.spinner("⏳ Menganalisis pesan..."):
                progress_text = "⏳ Memproses teks..."
                my_bar = st.progress(0, text=progress_text)
                
                for percent_complete in range(100):
                    time.sleep(0.01)
                    my_bar.progress(percent_complete + 1, text=progress_text)

                hasil = prediksi_pesan(
                    teks_input   = teks_input,
                    daftar_model = {
                        "Naive Bayes": model_naive_bayes,
                        "SVM"        : model_svm,
                    },
                    vectorizer   = vectorizer,
                    encoder      = encoder,
                    stop_words   = stop_words,
                    stemmer      = stemmer,
                    threshold    = THRESHOLD_PENIPUAN,
                )
                my_bar.empty()

            if hasil.get("error"):
                st.error(f"❌ {hasil['error']}")
            else:
                with st.container(border=True):
                    st.subheader("📊 Hasil Analisis")
                    
                    getattr(st, hasil["warna"])(f"### {hasil['status']}")

                    with st.expander("Lihat Detail Probabilitas & Kata Kunci"):
                        c1, c2 = st.columns(2)
                        c1.metric("🟢 Persentase Aman", f"{hasil['prob_aman']*100:.1f}%")
                        c2.metric("🔴 Persentase Penipuan", f"{hasil['prob_penipuan']*100:.1f}%")
                        
                        st.divider()
                        if hasil["sepakat"]:
                            st.caption("✅ Naive Bayes dan SVM memberikan hasil yang sama.")
                        else:
                            st.caption("⚠️ Model tidak sepakat — sistem memakai skor tertinggi.")

                        for nama, h in hasil["per_model"].items():
                            label = "🔴 PENIPUAN" if h["prediksi"] == "penipuan" else "🟢 AMAN"
                            st.markdown(f"**{nama}** — {label} (Risiko penipuan: `{h['prob_tipu']*100:.1f}%`)")
                            st.progress(float(h["prob_tipu"]))
                            if h["kata_kunci"]:
                                st.markdown("Kata kunci pemicu prediksi: " + ", ".join([f"`{kata}`" for kata in h["kata_kunci"]]))

                    st.subheader("🧭 Saran Keputusan")
                    if not hasil["sepakat"]:
                        st.warning(
                            "Model memberikan hasil yang berbeda. Perlakukan pesan ini sebagai pesan "
                            "mencurigakan dan verifikasi melalui Customer Service pada plaform resmi "
                            "atau tanyakan ke sesama driver sebelum mengikuti instruksinya."
                        )
                    elif hasil["prediksi"] == "penipuan":
                        if hasil["prob_penipuan"] >= 0.80:
                            st.error(
                                "Risiko sangat tinggi. Jangan ikuti instruksi dalam pesan seperti: "
                                "bagikan OTP, PIN, kata sandi, maupun data pribadi. Verifikasi "
                                "pengirim melalui platform resmi."
                            )
                        elif hasil["prob_penipuan"] >= 0.70:
                            st.warning(
                                "Risiko tinggi. Tunda tindakan yang diminta dan verifikasi "
                                "pesan melalui platform resmi. Jangan bagikan OTP, PIN, atau "
                                "kata sandi."
                            )
                        else:
                            st.warning(
                                "Ada indikasi yang perlu diperiksa. Berhati-hatilah sebelum "
                                "mengikuti instruksi atau membagikan informasi pribadi."
                            )
                    elif hasil["prob_aman"] >= 0.80:
                        st.success(
                            "Pesan aman berdasarkan analisis, tetapi tetap periksa "
                            "konteks dan identitas pengirim sebelum bertindak."
                        )
                    else:
                        st.warning(
                            "Pesan tidak menunjukkan indikasi kuat sebagai penipuan, tetapi "
                            "hasilnya belum meyakinkan. Tetap verifikasi sebelum bertindak."
                        )

                    st.caption(
                        "Saran ini berdasarkan prediksi sistem dan bukan jaminan bahwa "
                        "pesan aman atau penipuan. Tetap waspada!"
                    )

                # Simpan ke Riwayat
                per_model = hasil.get("per_model", {})
                nb_info = per_model.get("Naive Bayes", {})
                svm_info = per_model.get("SVM", {})
                st.session_state.riwayat.append({
                    "Waktu"                   : hasil["waktu"],
                    "Pesan"                   : teks_input[:100] + ("..." if len(teks_input) > 100 else ""),
                    "Prediksi"                : hasil["prediksi"].upper(),
                    "Probabilitas Penipuan"   : hasil["prob_penipuan"],
                    "Probabilitas Aman"       : hasil["prob_aman"],
                    "Model Sepakat"           : bool(hasil["sepakat"]),
                    "Kata Kunci"              : hasil["kata_kunci"],
                    "Prediksi Naive Bayes"    : nb_info["prediksi"].upper() if "prediksi" in nb_info else None,
                    "Probabilitas Naive Bayes": nb_info.get("prob_tipu"),
                    "Prediksi SVM"            : svm_info["prediksi"].upper() if "prediksi" in svm_info else None,
                    "Probabilitas SVM"        : svm_info.get("prob_tipu"),
                    "Threshold"               : hasil["threshold"],
                })
                localS.setItem("riwayat_sesi", st.session_state.riwayat)
                st.session_state.jumlah_prediksi += 1
                if hasil["prediksi"] == "penipuan":
                    st.session_state.jumlah_penipuan += 1
                
    else:
        st.info("Belum ada teks yang dianalisis. Silakan masukkan teks ke dalam kotak di atas dan tekan **'Deteksi Sekarang'**.")

# Halaman
halaman_1 = st.Page(halaman_analisis, title="Analisis Pesan", icon="🔍", default=True)
halaman_2 = st.Page("pages/riwayat.py", title="Riwayat Prediksi", icon="📜")

pg = st.navigation([halaman_1, halaman_2], position="top")

# Inisialisasi Local Storage (harus setelah st.navigation agar akses URL langsung tidak ter-reset)
localS = LocalStorage()

# Session State
if "riwayat" not in st.session_state:
    riwayat_tersimpan = localS.getItem("riwayat_sesi")
    if not isinstance(riwayat_tersimpan, list):
        riwayat_tersimpan = []

    st.session_state.riwayat = riwayat_tersimpan
    st.session_state.jumlah_prediksi = len(riwayat_tersimpan)
    st.session_state.jumlah_penipuan = sum(
        1 for r in riwayat_tersimpan if isinstance(r, dict) and r.get("Prediksi") == "PENIPUAN"
    )

# Inisialisasi threshold tetap di balik layar
st.session_state.threshold_analisis = THRESHOLD_PENIPUAN

# Sidebar: Panduan Cepat Driver (tampil di semua halaman)
st.sidebar.subheader("🛡️ Panduan Untuk Driver")

with st.sidebar.expander("🚩 Ciri-Ciri Chat Penipuan / Order Fiktif"):
    st.markdown(
        "- **Customer meminta kode OTP / PIN / Foto SMS:** Mengaku butuh kode verifikasi atau "
        "*screenshot* SMS untuk klaim/pengembalian dana.\n"
        "- **Transfer di Luar Aplikasi:** Meminta uang talangan, isi pulsa, atau "
        "transfer e-wallet (GoPay/OVO/Dana) di luar sistem.\n"
        "- **Mengaku Kantor & Mengancam:** Mengatasnamakan CS dan mendesak "
        "dengan ancaman akun diblokir atau *suspend*.\n"
        "- **Link / Aplikasi Palsu:** Menyuruh klik tautan asing atau mengunduh "
        "APK di luar toko aplikasi resmi."
    )

with st.sidebar.expander("⚡ Langkah Cepat Untuk Antisipasi"):
    st.markdown(
        "1. **Jangan bagikan data pribadi** (kode OTP, PIN, kata sandi, foto "
        "KTP, atau struk + KTP).\n"
        "2. **Tolak transaksi luar aplikasi** dan tetap berkomunikasi lewat "
        "chat resmi.\n"
        "3. **Ambil tangkapan layar (*screenshot*)** percakapan sebagai bukti.\n"
        "4. **Batalkan dengan alasan mencurigakan** dan laporkan melalui menu "
        "Pusat Bantuan resmi aplikasi mitra."
    )

st.sidebar.divider()
st.sidebar.markdown(
    "<div style='text-align: center; color: grey;'>GuardRide v2.0</div>",
    unsafe_allow_html=True,
)

terapkan_background(BACKGROUND_PATH)
pg.run()