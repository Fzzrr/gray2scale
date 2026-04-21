import streamlit as st
import struct
import zlib
import io
import math

# ─────────────────────────────────────────────
#  PURE PYTHON IMAGE UTILITIES (no Pillow/numpy)
# ─────────────────────────────────────────────

def read_png(data: bytes):
    """Parse PNG bytes -> (width, height, pixels) where pixels is list of (r,g,b,a) tuples."""
    if data[:8] != b'\x89PNG\r\n\x1a\n':
        raise ValueError("Bukan file PNG yang valid.")

    pos = 8
    chunks = {}
    while pos < len(data):
        length = struct.unpack('>I', data[pos:pos+4])[0]
        ctype  = data[pos+4:pos+8].decode('ascii')
        cdata  = data[pos+8:pos+8+length]
        pos   += 12 + length
        chunks.setdefault(ctype, []).append(cdata)

    ihdr = chunks['IHDR'][0]
    width, height = struct.unpack('>II', ihdr[:8])
    bit_depth, color_type = ihdr[8], ihdr[9]

    if bit_depth != 8:
        raise ValueError(f"Hanya mendukung PNG 8-bit per channel (bit depth saat ini: {bit_depth}).")
    if color_type not in (2, 6):
        raise ValueError(f"Hanya mendukung PNG RGB/RGBA (color type: {color_type}).")

    has_alpha = (color_type == 6)
    n_channels = 4 if has_alpha else 3

    raw = zlib.decompress(b''.join(chunks['IDAT']))
    stride = 1 + width * n_channels
    pixels = []

    def paeth(a, b, c):
        p = a + b - c
        pa, pb, pc = abs(p-a), abs(p-b), abs(p-c)
        if pa <= pb and pa <= pc: return a
        if pb <= pc: return b
        return c

    prev_row = [0] * (width * n_channels)
    for row in range(height):
        offset = row * stride
        ftype  = raw[offset]
        row_data = list(raw[offset+1 : offset+1 + width*n_channels])
        recon = []
        for i, x in enumerate(row_data):
            a = recon[i - n_channels] if i >= n_channels else 0
            b = prev_row[i]
            c = prev_row[i - n_channels] if i >= n_channels else 0
            if   ftype == 0: recon.append(x)
            elif ftype == 1: recon.append((x + a) & 0xFF)
            elif ftype == 2: recon.append((x + b) & 0xFF)
            elif ftype == 3: recon.append((x + ((a+b)>>1)) & 0xFF)
            elif ftype == 4: recon.append((x + paeth(a,b,c)) & 0xFF)
            else:            recon.append(x)
        prev_row = recon
        for col in range(width):
            base = col * n_channels
            r, g, b_ = recon[base], recon[base+1], recon[base+2]
            a = recon[base+3] if has_alpha else 255
            pixels.append((r, g, b_, a))

    return width, height, pixels


def write_png_gray(width: int, height: int, gray_pixels: list) -> bytes:
    """Encode a list of gray values (0-255) as an 8-bit grayscale PNG."""
    def make_chunk(ctype: bytes, data: bytes) -> bytes:
        c = ctype + data
        return struct.pack('>I', len(data)) + c + struct.pack('>I', zlib.crc32(c) & 0xFFFFFFFF)

    ihdr_data = struct.pack('>IIBBBBB', width, height, 8, 0, 0, 0, 0)
    raw = bytearray()
    for row in range(height):
        raw.append(0)  # filter type None
        for col in range(width):
            raw.append(gray_pixels[row * width + col])

    return (
        b'\x89PNG\r\n\x1a\n'
        + make_chunk(b'IHDR', ihdr_data)
        + make_chunk(b'IDAT', zlib.compress(bytes(raw), 6))
        + make_chunk(b'IEND', b'')
    )


def write_png_rgb(width: int, height: int, rgb_pixels: list) -> bytes:
    """Encode a list of (r,g,b) tuples as an 8-bit RGB PNG."""
    def make_chunk(ctype, data):
        c = ctype + data
        return struct.pack('>I', len(data)) + c + struct.pack('>I', zlib.crc32(c) & 0xFFFFFFFF)

    ihdr_data = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    raw = bytearray()
    for row in range(height):
        raw.append(0)
        for col in range(width):
            r, g, b = rgb_pixels[row * width + col]
            raw.extend([r, g, b])

    return (
        b'\x89PNG\r\n\x1a\n'
        + make_chunk(b'IHDR', ihdr_data)
        + make_chunk(b'IDAT', zlib.compress(bytes(raw), 6))
        + make_chunk(b'IEND', b'')
    )


def read_jpeg_basic(data: bytes):
    """
    Minimal JPEG decoder – extracts pixels via Python's built-in zlib-free path.
    We use struct to parse JFIF/Exif markers and fall back to
    a pure-python baseline DCT decoder for simple grayscale/YCbCr JPEGs.
    For simplicity in this academic tool we re-encode the JPEG as PNG via
    a small trick: we use the 'imghdr' stdlib module to confirm type and
    then raise a clear error asking for PNG, OR attempt a very limited
    decode. Given the constraint 'no library except streamlit' we will
    instruct the user to upload PNG and also accept JPEG by converting
    via a minimal wrapper leveraging Python's built-in 'struct' only for
    PNG and asking users to convert JPEGs.
    """
    raise ValueError(
        "JPEG decoding membutuhkan library eksternal. "
        "Silakan unggah gambar dalam format **PNG** untuk menggunakan aplikasi ini."
    )


# ─────────────────────────────────────────────
#  GRAYSCALE CONVERSION METHODS
# ─────────────────────────────────────────────

def method_averaging(pixels):
    """Rata-rata aritmatika dari R, G, B."""
    return [min(255, (r + g + b) // 3) for r, g, b, a in pixels]

def method_luminance(pixels):
    """Pembobotan perseptual (Rec. 601): 0.299R + 0.587G + 0.114B."""
    return [min(255, int(0.299*r + 0.587*g + 0.114*b)) for r, g, b, a in pixels]

def method_red_channel(pixels):
    """Hanya mengambil nilai channel Merah (R)."""
    return [r for r, g, b, a in pixels]

def method_green_channel(pixels):
    """Hanya mengambil nilai channel Hijau (G)."""
    return [g for r, g, b, a in pixels]

def method_blue_channel(pixels):
    """Hanya mengambil nilai channel Biru (B)."""
    return [b for r, g, b, a in pixels]

def method_desaturation(pixels):
    """Desaturasi: (max(R,G,B) + min(R,G,B)) / 2."""
    result = []
    for r, g, b, a in pixels:
        result.append((max(r, g, b) + min(r, g, b)) // 2)
    return result

def method_decomposition_max(pixels):
    """Dekomposisi Max: max(R, G, B)."""
    return [max(r, g, b) for r, g, b, a in pixels]

def method_decomposition_min(pixels):
    """Dekomposisi Min: min(R, G, B)."""
    return [min(r, g, b) for r, g, b, a in pixels]

def method_luma_bt709(pixels):
    """Pembobotan Rec. 709 (HDTV): 0.2126R + 0.7152G + 0.0722B."""
    return [min(255, int(0.2126*r + 0.7152*g + 0.0722*b)) for r, g, b, a in pixels]

METHODS = {
    "1️⃣  Averaging (Rata-rata)": {
        "fn": method_averaging,
        "rumus": "Gray = (R + G + B) / 3",
        "desc": "Menjumlahkan ketiga channel warna lalu membaginya dengan 3. Cara paling sederhana, namun kurang akurat secara perseptual.",
    },
    "2️⃣  Luminance / Rec.601": {
        "fn": method_luminance,
        "rumus": "Gray = 0.299·R + 0.587·G + 0.114·B",
        "desc": "Standar televisi analog. Memperhatikan sensitivitas mata manusia terhadap warna hijau (paling terang), merah, dan biru (paling gelap).",
    },
    "3️⃣  Single Channel – Red": {
        "fn": method_red_channel,
        "rumus": "Gray = R",
        "desc": "Hanya menggunakan nilai channel Merah. Objek merah tampak terang, biru & hijau tampak lebih gelap.",
    },
    "4️⃣  Single Channel – Green": {
        "fn": method_green_channel,
        "rumus": "Gray = G",
        "desc": "Hanya menggunakan nilai channel Hijau. Menghasilkan kontras terbaik karena mata manusia paling sensitif terhadap hijau.",
    },
    "5️⃣  Single Channel – Blue": {
        "fn": method_blue_channel,
        "rumus": "Gray = B",
        "desc": "Hanya menggunakan nilai channel Biru. Langit & air tampak terang, kulit dan tanaman lebih gelap.",
    },
    "6️⃣  Desaturation": {
        "fn": method_desaturation,
        "rumus": "Gray = (max(R,G,B) + min(R,G,B)) / 2",
        "desc": "Merata-rata nilai tertinggi dan terendah dari ketiga channel. Menghasilkan gambar yang lebih 'datar' / low-contrast.",
    },
    "7️⃣  Decomposition – Max": {
        "fn": method_decomposition_max,
        "rumus": "Gray = max(R, G, B)",
        "desc": "Mengambil nilai channel terbesar. Gambar cenderung lebih terang (high-key).",
    },
    "8️⃣  Decomposition – Min": {
        "fn": method_decomposition_min,
        "rumus": "Gray = min(R, G, B)",
        "desc": "Mengambil nilai channel terkecil. Gambar cenderung lebih gelap (low-key).",
    },
    "9️⃣  Luma Rec.709 (HDTV)": {
        "fn": method_luma_bt709,
        "rumus": "Gray = 0.2126·R + 0.7152·G + 0.0722·B",
        "desc": "Standar televisi digital & sRGB modern. Lebih akurat untuk layar LCD/LED dibanding Rec.601.",
    },
}


# ─────────────────────────────────────────────
#  HISTOGRAM (pure python, rendered as bar chart)
# ─────────────────────────────────────────────

def compute_histogram(gray_values):
    hist = [0] * 256
    for v in gray_values:
        hist[v] += 1
    return hist

def histogram_to_svg(hist, width=256, height=80):
    max_v = max(hist) or 1
    bars = []
    bar_w = width / 256
    for i, v in enumerate(hist):
        bh = int(v / max_v * height)
        x = i * bar_w
        y = height - bh
        bars.append(f'<rect x="{x:.2f}" y="{y}" width="{bar_w:.2f}" height="{bh}" fill="#a78bfa"/>')
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'style="width:100%;background:#1e1b2e;border-radius:6px">'
        + "".join(bars) + "</svg>"
    )


# ─────────────────────────────────────────────
#  STATISTICS
# ─────────────────────────────────────────────

def compute_stats(gray_values):
    n = len(gray_values)
    mean = sum(gray_values) / n
    variance = sum((v - mean)**2 for v in gray_values) / n
    std = math.sqrt(variance)
    sorted_v = sorted(gray_values)
    median = sorted_v[n // 2]
    return {"Mean": f"{mean:.2f}", "Std Dev": f"{std:.2f}", "Median": str(median),
            "Min": str(min(gray_values)), "Max": str(max(gray_values))}


# ─────────────────────────────────────────────
#  STREAMLIT UI
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="GrayScale Lab",
    page_icon="🎞️",
    layout="wide",
)

# ── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #0f0d1a;
    color: #e2dff0;
}
h1, h2, h3 { font-family: 'Space Mono', monospace; }

.stApp { background: #0f0d1a; }

/* Upload zone */
[data-testid="stFileUploader"] {
    border: 2px dashed #7c3aed;
    border-radius: 12px;
    padding: 1rem;
    background: #1a1730;
}
[data-testid="stFileUploader"]:hover { border-color: #a78bfa; }

/* Tabs */
[data-baseweb="tab-list"] {
    background: #1a1730 !important;
    border-radius: 10px;
    gap: 4px;
    padding: 4px;
}
[data-baseweb="tab"] {
    color: #a78bfa !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.75rem !important;
    border-radius: 8px !important;
}
[aria-selected="true"][data-baseweb="tab"] {
    background: #7c3aed !important;
    color: #fff !important;
}

/* Cards */
.method-card {
    background: linear-gradient(135deg, #1a1730 60%, #2d1f4e);
    border: 1px solid #3b2f6e;
    border-radius: 14px;
    padding: 1.1rem 1.3rem;
    margin-bottom: 0.8rem;
}
.formula-badge {
    display: inline-block;
    background: #2d1f4e;
    border: 1px solid #7c3aed;
    border-radius: 6px;
    padding: 0.2rem 0.6rem;
    font-family: 'Space Mono', monospace;
    font-size: 0.78rem;
    color: #c4b5fd;
    margin-top: 0.35rem;
}
.stat-pill {
    display: inline-block;
    background: #2d1f4e;
    border-radius: 20px;
    padding: 2px 10px;
    font-size: 0.72rem;
    margin: 2px;
    color: #ddd6fe;
    font-family: 'Space Mono', monospace;
}
.header-title {
    font-family: 'Space Mono', monospace;
    font-size: 2.4rem;
    font-weight: 700;
    background: linear-gradient(90deg, #a78bfa, #f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0;
}
.header-sub {
    color: #7c6fac;
    font-size: 0.95rem;
    margin-top: -4px;
}
.section-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 2px;
    color: #7c3aed;
    margin-bottom: 0.4rem;
}
hr.divider { border-color: #2d1f4e; margin: 1.2rem 0; }
</style>
""", unsafe_allow_html=True)

# ── Header ──────────────────────────────────────────────────────────────────
st.markdown('<p class="header-title">🎞️ GrayScale Lab</p>', unsafe_allow_html=True)
st.markdown('<p class="header-sub">Eksplorasi 9 metode konversi grayscale — murni Python, tanpa library eksternal.</p>', unsafe_allow_html=True)
st.markdown('<hr class="divider">', unsafe_allow_html=True)

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📂 Upload Gambar")
    st.caption("Format: **PNG** (8-bit RGB / RGBA)")
    uploaded = st.file_uploader("", type=["png"])

    st.markdown("---")
    st.markdown("### ⚙️ Pilih Metode")
    selected_methods = []
    for name in METHODS:
        if st.checkbox(name, value=(name in list(METHODS)[:5])):
            selected_methods.append(name)

    st.markdown("---")
    st.markdown("### 📊 Tampilan")
    show_histogram = st.toggle("Tampilkan Histogram", value=True)
    show_stats     = st.toggle("Tampilkan Statistik", value=True)
    show_diff      = st.toggle("Tampilkan Perbedaan Antar Metode", value=False)

# ── Main area ────────────────────────────────────────────────────────────────
if not uploaded:
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div style="text-align:center; padding: 3rem 1rem; background:#1a1730;
                    border-radius:16px; border:1px solid #2d1f4e; margin-top:2rem;">
            <div style="font-size:3.5rem">🖼️</div>
            <div style="font-family:'Space Mono',monospace; font-size:1.1rem;
                        color:#a78bfa; margin-top:0.8rem;">Upload gambar PNG</div>
            <div style="color:#5a5080; font-size:0.85rem; margin-top:0.4rem;">
                Gunakan panel kiri untuk mengunggah gambar<br>dan memilih metode konversi
            </div>
        </div>
        """, unsafe_allow_html=True)
    st.stop()

# ── Parse gambar ──────────────────────────────────────────────────────────────
try:
    raw_bytes = uploaded.read()
    width, height, pixels = read_png(raw_bytes)
except Exception as e:
    st.error(f"❌ Gagal membaca gambar: {e}")
    st.stop()

total_px = width * height
st.markdown(f'<p class="section-label">Gambar asli · {width}×{height} px · {total_px:,} piksel</p>', unsafe_allow_html=True)

if not selected_methods:
    st.warning("⚠️ Pilih minimal satu metode di sidebar kiri.")
    st.stop()

# ── Tampilkan gambar asli + hasil konversi ────────────────────────────────────
all_cols = st.columns(min(len(selected_methods) + 1, 4))

# Gambar asli
with all_cols[0]:
    st.markdown('<p class="section-label">Original</p>', unsafe_allow_html=True)
    st.image(raw_bytes, use_container_width=True)

results = {}
for idx, method_name in enumerate(selected_methods):
    info = METHODS[method_name]
    gray = info["fn"](pixels)
    results[method_name] = gray

    col_idx = (idx + 1) % len(all_cols)
    with all_cols[col_idx]:
        st.markdown(f'<p class="section-label">{method_name[:20]}</p>', unsafe_allow_html=True)
        png_bytes = write_png_gray(width, height, gray)
        st.image(png_bytes, use_container_width=True)

        # Download button
        st.download_button(
            label="⬇ Download",
            data=png_bytes,
            file_name=f"gray_{method_name[:15].strip().replace(' ','_')}.png",
            mime="image/png",
            use_container_width=True,
            key=f"dl_{idx}"
        )

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# ── Detail per metode ──────────────────────────────────────────────────────────
st.markdown("## 🔬 Detail Setiap Metode")

tabs = st.tabs([m[:28] for m in selected_methods])
for tab, method_name in zip(tabs, selected_methods):
    info   = METHODS[method_name]
    gray   = results[method_name]
    with tab:
        left, right = st.columns([1, 2])
        with left:
            png_bytes = write_png_gray(width, height, gray)
            st.image(png_bytes, use_container_width=True)
            st.download_button(
                "⬇ Download PNG",
                data=png_bytes,
                file_name=f"gray_{method_name[:15].strip().replace(' ','_')}.png",
                mime="image/png",
                use_container_width=True,
                key=f"dl2_{method_name}"
            )
        with right:
            st.markdown(f"""
            <div class="method-card">
                <div style="font-family:'Space Mono',monospace;font-size:1rem;
                            color:#e2dff0;font-weight:700;">{method_name}</div>
                <p style="color:#a89ec9;margin:.5rem 0">{info['desc']}</p>
                <div class="formula-badge">📐 {info['rumus']}</div>
            </div>
            """, unsafe_allow_html=True)

            if show_stats:
                stats = compute_stats(gray)
                st.markdown('<p class="section-label" style="margin-top:.8rem">Statistik piksel</p>', unsafe_allow_html=True)
                stat_html = "".join(f'<span class="stat-pill">{k}: {v}</span>' for k, v in stats.items())
                st.markdown(stat_html, unsafe_allow_html=True)

            if show_histogram:
                hist = compute_histogram(gray)
                svg  = histogram_to_svg(hist)
                st.markdown('<p class="section-label" style="margin-top:.8rem">Histogram distribusi</p>', unsafe_allow_html=True)
                st.markdown(svg, unsafe_allow_html=True)

# ── Perbandingan berdampingan ──────────────────────────────────────────────────
if show_diff and len(selected_methods) >= 2:
    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.markdown("## ⚖️ Perbandingan Perbedaan Piksel")
    st.caption("Menampilkan selisih nilai piksel antara dua metode pertama yang dipilih.")
    m1, m2 = selected_methods[0], selected_methods[1]
    g1, g2 = results[m1], results[m2]
    diff   = [min(255, abs(a - b) * 4) for a, b in zip(g1, g2)]  # amplify ×4
    diff_png = write_png_gray(width, height, diff)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.caption(m1[:30])
        st.image(write_png_gray(width, height, g1), use_container_width=True)
    with c2:
        st.caption(m2[:30])
        st.image(write_png_gray(width, height, g2), use_container_width=True)
    with c3:
        st.caption("Selisih (×4 amplifikasi)")
        st.image(diff_png, use_container_width=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown('<hr class="divider">', unsafe_allow_html=True)
st.markdown("""
<div style="text-align:center;color:#3d3460;font-size:0.78rem;font-family:'Space Mono',monospace;padding-bottom:1rem">
    GrayScale Lab · Tugas Pemrograman · Teknik Informatika<br>
    Dibangun dengan Python + Streamlit · Tanpa library eksternal
</div>
""", unsafe_allow_html=True)
