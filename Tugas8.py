import numpy as np
import cv2
import matplotlib.pyplot as plt
import pywt
import os
import time

# ==========================================
# 1. SIAPKAN 2 CITRA DENGAN KARAKTERISTIK BERBEDA (INPUT USER)
# ==========================================

PATH_CITRA_NATURAL = "natural.jpeg" 
PATH_CITRA_PERIODIC = "noise.jpg"

def load_image(path):
    if not os.path.exists(path):
        print(f"[Peringatan] File '{path}' tidak ditemukan! Menggunakan citra default untuk sementara.")
        img = np.zeros((256, 256), dtype=np.uint8)
        cv2.circle(img, (128, 128), 60, 180, -1)
        return img
    
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    target_size = (512, 512)
    img_resized = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
    return img_resized

img_natural = load_image(PATH_CITRA_NATURAL)
img_periodic = load_image(PATH_CITRA_PERIODIC)


# ==========================================
# FUNGSI METRIK (PSNR)
# ==========================================
def calculate_psnr(original, processed):
    # Menghitung PSNR antara citra asli dan citra hasil olahan
    mse = np.mean((original - processed) ** 2)
    if mse == 0:
        return float('inf')
    max_pixel = 255.0
    psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
    return psnr


# ==========================================
# 2. IMPLEMENTASI TRANSFORMASI FOURIER (FFT)
# ==========================================
def analyze_fft(img):
    f_transform = np.fft.fft2(img)
    f_shift = np.fft.fftshift(f_transform)
    
    magnitude_spectrum = 20 * np.log(np.abs(f_shift) + 1)
    phase_spectrum = np.angle(f_shift)
    
    # Rekonstruksi dari Fase Saja
    f_phase_only = np.exp(1j * np.angle(f_transform))
    img_phase_only = np.abs(np.fft.ifft2(f_phase_only))
    img_phase_only = cv2.normalize(img_phase_only, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    # Rekonstruksi dari Magnitudo Saja
    f_mag_only = np.abs(f_transform) * np.exp(1j * 0)
    img_mag_only = np.abs(np.fft.ifft2(f_mag_only))
    img_mag_only = cv2.normalize(img_mag_only, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    return magnitude_spectrum, phase_spectrum, img_phase_only, img_mag_only


# ==========================================
# 3. FILTERING DI DOMAIN FREKUENSI
# ==========================================
def create_ideal_filter(shape, cutoff, filter_type='lowpass'):
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    mask = np.zeros((rows, cols), np.uint8) if filter_type == 'lowpass' else np.ones((rows, cols), np.uint8)
    
    y, x = np.ogrid[-crow:rows-crow, -ccol:cols-ccol]
    mask_area = x*x + y*y <= cutoff*cutoff
    
    if filter_type == 'lowpass':
        mask[mask_area] = 1
    else:
        mask[mask_area] = 0
    return mask

def create_gaussian_filter(shape, cutoff, filter_type='lowpass'):
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    y, x = np.ogrid[-crow:rows-crow, -ccol:cols-ccol]
    duv = x*x + y*y
    h = np.exp(-duv / (2 * (cutoff ** 2)))
    if filter_type == 'highpass':
        h = 1 - h
    return h

def apply_frequency_filter(img, mask):
    f_transform = np.fft.fft2(img)
    f_shift = np.fft.fftshift(f_transform)
    filtered_shift = f_shift * mask
    f_ishift = np.fft.ifftshift(filtered_shift)
    img_back = np.abs(np.fft.ifft2(f_ishift))
    return np.clip(img_back, 0, 255).astype(np.uint8)

def apply_notch_filter(img, cutoff=8):
    f_transform = np.fft.fft2(img)
    f_shift = np.fft.fftshift(f_transform)
    rows, cols = img.shape
    crow, ccol = rows // 2, cols // 2
    
    mask = np.ones((rows, cols), dtype=np.float32)
    magnitude = np.abs(f_shift)
    
    magnitude[max(0, crow-10):min(rows, crow+10), max(0, ccol-10):min(cols, ccol+10)] = 0
    peaks = np.argwhere(magnitude > magnitude.max() * 0.4)
    
    for p in peaks:
        pr, pc = p
        cv2.circle(mask, (pc, pr), cutoff, 0, -1)
        
    filtered_shift = f_shift * mask
    img_back = np.abs(np.fft.ifft2(np.fft.ifftshift(filtered_shift)))
    return np.clip(img_back, 0, 255).astype(np.uint8), mask


# ==========================================
# 4. IMPLEMENTASI TRANSFORMASI WAVELET
# ==========================================
def analyze_wavelet(img, wavelet_name='db4'):
    coeffs = pywt.wavedec2(img, wavelet_name, level=2)
    cA2, (cH2, cV2, cD2), (cH1, cV1, cD1) = coeffs
    
    # Rekonstruksi hanya memakai koefisien Aproksimasi level 2
    coeffs_selected = [cA2, (None, None, None), (None, None, None)]
    img_reconstructed = pywt.waverec2(coeffs_selected, wavelet_name)
    
    # SOLUSI: Potong kembali hasil rekonstruksi agar tepat sama dengan dimensi citra input (mencegah error shapes)
    img_reconstructed = img_reconstructed[:img.shape[0], :img.shape[1]]
    img_reconstructed = np.clip(img_reconstructed, 0, 255).astype(np.uint8)
    
    return cA2, cH2, cV2, cD2, cH1, cV1, cD1, img_reconstructed


# ==========================================
# PROSES DAN PENCATATAN METRIK
# ==========================================

# Dictionary untuk menyimpan data hasil pengujian
metrics_results = {}

# --- Eksekusi Task 2 (FFT) ---
t_start = time.time()
mag_spec, phase_spec, rec_phase, rec_mag = analyze_fft(img_natural)
t_fft = (time.time() - t_start) * 1000  # konversi ke milidetik (ms)

metrics_results['FFT Rekonstruksi (Fase)'] = {'waktu': t_fft, 'psnr': calculate_psnr(img_natural, rec_phase)}
metrics_results['FFT Rekonstruksi (Mag)'] = {'waktu': t_fft, 'psnr': calculate_psnr(img_natural, rec_mag)}

# --- Eksekusi Task 3 (Filtering Frekuensi) ---
# Ideal Lowpass
t_start = time.time()
mask_ideal_lp = create_ideal_filter(img_natural.shape, cutoff=30, filter_type='lowpass')
img_ideal_lp = apply_frequency_filter(img_natural, mask_ideal_lp)
metrics_results['Ideal Lowpass'] = {'waktu': (time.time() - t_start) * 1000, 'psnr': calculate_psnr(img_natural, img_ideal_lp)}

# Ideal Highpass
t_start = time.time()
mask_ideal_hp = create_ideal_filter(img_natural.shape, cutoff=15, filter_type='highpass')
img_ideal_hp = apply_frequency_filter(img_natural, mask_ideal_hp)
metrics_results['Ideal Highpass'] = {'waktu': (time.time() - t_start) * 1000, 'psnr': calculate_psnr(img_natural, img_ideal_hp)}

# Gaussian Lowpass
t_start = time.time()
mask_gauss_lp = create_gaussian_filter(img_natural.shape, cutoff=30, filter_type='lowpass')
img_gauss_lp = apply_frequency_filter(img_natural, mask_gauss_lp)
metrics_results['Gaussian Lowpass'] = {'waktu': (time.time() - t_start) * 1000, 'psnr': calculate_psnr(img_natural, img_gauss_lp)}

# Gaussian Highpass
t_start = time.time()
mask_gauss_hp = create_gaussian_filter(img_natural.shape, cutoff=15, filter_type='highpass')
img_gauss_hp = apply_frequency_filter(img_natural, mask_gauss_hp)
metrics_results['Gaussian Highpass'] = {'waktu': (time.time() - t_start) * 1000, 'psnr': calculate_psnr(img_natural, img_gauss_hp)}

# Notch Filter (Citra Periodic)
t_start = time.time()
img_notch_filtered, notch_mask = apply_notch_filter(img_periodic, cutoff=6)
metrics_results['Notch Filter'] = {'waktu': (time.time() - t_start) * 1000, 'psnr': calculate_psnr(img_periodic, img_notch_filtered)}

# --- Eksekusi Task 4 (Wavelet) ---
wavelet_type = 'db4'  
t_start = time.time()
cA2, cH2, cV2, cD2, cH1, cV1, cD1, img_wavelet_rec = analyze_wavelet(img_natural, wavelet_type)
metrics_results['Wavelet Rec (cA2)'] = {'waktu': (time.time() - t_start) * 1000, 'psnr': calculate_psnr(img_natural, img_wavelet_rec)}


# ==========================================
# MENAMPILKAN TABEL METRIK DI TERMINAL
# ==========================================
print("\n" + "="*65)
print(f"{'METODE PENGOLAHAN CITRA':<30} | {'PSNR (dB)':<12} | {'WAKTU (ms)':<12}")
print("="*65)
for metode, data in metrics_results.items():
    psnr_val = f"{data['psnr']:.2f}" if data['psnr'] != float('inf') else "Inf"
    print(f"{metode:<30} | {psnr_val:<12} | {data['waktu']:.2f} ms")
print("="*65 + "\n")


# ==========================================
# VISUALISASI GAMBAR & GRAFIK METRIK
# ==========================================

# --- Jendela 1: Gambar Task 2 ---
plt.figure(figsize=(12, 8))
plt.suptitle("Task 2: Analisis & Rekonstruksi FFT (Citra Natural)", fontsize=12, fontweight='bold')
plt.subplot(2, 3, 1), plt.imshow(img_natural, cmap='gray'), plt.title("Citra Asli")
plt.subplot(2, 3, 2), plt.imshow(mag_spec, cmap='gray'), plt.title("Magnitude Spectrum")
plt.subplot(2, 3, 3), plt.imshow(phase_spec, cmap='gray'), plt.title("Phase Spectrum")
plt.subplot(2, 3, 5), plt.imshow(rec_phase, cmap='gray'), plt.title(f"Rekonstruksi Fase\nPSNR: {metrics_results['FFT Rekonstruksi (Fase)']['psnr']:.2f} dB")
plt.subplot(2, 3, 6), plt.imshow(rec_mag, cmap='gray'), plt.title(f"Rekonstruksi Mag\nPSNR: {metrics_results['FFT Rekonstruksi (Mag)']['psnr']:.2f} dB")
plt.tight_layout()

# --- Jendela 2: Gambar Task 3 ---
plt.figure(figsize=(14, 9))
plt.suptitle("Task 3: Filtering Domain Frekuensi", fontsize=12, fontweight='bold')
plt.subplot(2, 4, 1), plt.imshow(img_ideal_lp, cmap='gray'), plt.title(f"Ideal LP\nPSNR: {metrics_results['Ideal Lowpass']['psnr']:.2f} dB")
plt.subplot(2, 4, 2), plt.imshow(img_ideal_hp, cmap='gray'), plt.title(f"Ideal HP\nPSNR: {metrics_results['Ideal Highpass']['psnr']:.2f} dB")
plt.subplot(2, 4, 3), plt.imshow(img_gauss_lp, cmap='gray'), plt.title(f"Gaussian LP\nPSNR: {metrics_results['Gaussian Lowpass']['psnr']:.2f} dB")
plt.subplot(2, 4, 4), plt.imshow(img_gauss_hp, cmap='gray'), plt.title(f"Gaussian HP\nPSNR: {metrics_results['Gaussian Highpass']['psnr']:.2f} dB")
plt.subplot(2, 4, 5), plt.imshow(img_periodic, cmap='gray'), plt.title("Citra Noise Periodik")
f_temp = np.fft.fftshift(np.fft.fft2(img_periodic))
plt.subplot(2, 4, 6), plt.imshow(20*np.log(np.abs(f_temp)+1), cmap='gray'), plt.title("FFT Noise")
plt.subplot(2, 4, 7), plt.imshow(notch_mask, cmap='gray'), plt.title("Notch Filter Mask")
plt.subplot(2, 4, 8), plt.imshow(img_notch_filtered, cmap='gray'), plt.title(f"Hasil Notch\nPSNR: {metrics_results['Notch Filter']['psnr']:.2f} dB")
plt.tight_layout()

# --- Jendela 3: Gambar Task 4 ---
plt.figure(figsize=(12, 9))
plt.suptitle(f"Task 4: Transformasi Wavelet 2-Level ({wavelet_type})", fontsize=12, fontweight='bold')
plt.subplot(3, 3, 1), plt.imshow(cA2, cmap='gray'), plt.title("Aproksimasi Lvl 2 (cA2)")
plt.subplot(3, 3, 2), plt.imshow(cH2, cmap='gray'), plt.title("Horizontal Lvl 2 (cH2)")
plt.subplot(3, 3, 3), plt.imshow(cV2, cmap='gray'), plt.title("Vertical Lvl 2 (cV2)")
plt.subplot(3, 3, 4), plt.imshow(cD2, cmap='gray'), plt.title("Diagonal Lvl 2 (cD2)")
plt.subplot(3, 3, 5), plt.imshow(cH1, cmap='gray'), plt.title("Horizontal Lvl 1 (cH1)")
plt.subplot(3, 3, 6), plt.imshow(cV1, cmap='gray'), plt.title("Vertical Lvl 1 (cV1)")
plt.subplot(3, 3, 7), plt.imshow(cD1, cmap='gray'), plt.title("Diagonal Lvl 1 (cD1)")
plt.subplot(3, 3, 8), plt.imshow(img_natural, cmap='gray'), plt.title("Citra Asli")
plt.subplot(3, 3, 9), plt.imshow(img_wavelet_rec, cmap='gray'), plt.title(f"Rekonstruksi cA2\nPSNR: {metrics_results['Wavelet Rec (cA2)']['psnr']:.2f} dB")
plt.tight_layout()

# --- Jendela 4: DIAGRAM BATANG PERBANDINGAN METRIK ---
nama_metode = list(metrics_results.keys())
nilai_psnr = [data['psnr'] if data['psnr'] != float('inf') else 0 for data in metrics_results.values()]
nilai_waktu = [data['waktu'] for data in metrics_results.values()]

fig, ax1 = plt.subplots(figsize=(12, 6))
plt.suptitle("Perbandingan Kinerja Metrik Pengolahan Citra", fontsize=14, fontweight='bold')

# Bar Plot 1: PSNR (Sumbu Y Sebelah Kiri - Warna Biru)
color = 'tab:blue'
ax1.set_xlabel('Metode / Jenis Pengolahan', fontweight='bold')
ax1.set_ylabel('PSNR (dB) - Makin Tinggi Makin Mirip Asli', color=color, fontweight='bold')
bars1 = ax1.bar(np.arange(len(nama_metode)) - 0.2, nilai_psnr, width=0.4, color=color, label='PSNR (dB)')
ax1.tick_params(axis='y', labelcolor=color)
ax1.set_xticks(np.arange(len(nama_metode)))
ax1.set_xticklabels(nama_metode, rotation=25, ha='right')

# Bar Plot 2: Waktu Komputasi (Sumbu Y Sebelah Kanan - Warna Merah)
ax2 = ax1.twinx()
color = 'tab:red'
ax2.set_ylabel('Waktu Komputasi (ms) - Makin Rendah Makin Cepat', color=color, fontweight='bold')
bars2 = ax2.bar(np.arange(len(nama_metode)) + 0.2, nilai_waktu, width=0.4, color=color, label='Waktu (ms)')
ax2.tick_params(axis='y', labelcolor=color)

fig.tight_layout()
plt.show()