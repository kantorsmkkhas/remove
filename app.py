import shutil # Tambahkan di baris paling atas
import os
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

app = Flask(__name__)
# Gunakan path static/uploads agar sinkron dengan index.html terbaru
app.config['UPLOAD_FOLDER'] = os.path.join('static', 'uploads')

if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])
    
@app.route('/download_all')
def download_all():
    # Folder tempat hasil bersih disimpan
    folder_path = app.config['UPLOAD_FOLDER']
    zip_path = 'static/hasil_bersih'
    
    # Membuat file ZIP dari folder uploads
    shutil.make_archive(zip_path, 'zip', folder_path)
    
    return send_file(zip_path + '.zip', as_attachment=True)

def remove_watermark(image_path):
    img = cv2.imread(image_path)
    if img is None: return None
    
    h, w, _ = img.shape

    # 1. Area Pencarian (Dibuat sedikit lebih besar agar pasti kena)
    # Kita ambil 25% lebar dan 20% tinggi dari pojok kanan bawah
    roi_x, roi_y = int(w * 0.75), int(h * 0.80)
    roi = img[roi_y:h, roi_x:w]

    # 2. Konversi ke Grayscale
    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    
    # 3. Gunakan Threshold yang lebih rendah (150) agar logo samar terdeteksi
    # Jika logo putih terang, ini akan menangkapnya dengan baik
    _, mask_roi = cv2.threshold(gray_roi, 150, 255, cv2.THRESH_BINARY)

    # 4. Filter Noise (Menghilangkan bintik-bintik kecil yang bukan logo)
    kernel_clean = np.ones((2,2), np.uint8)
    mask_roi = cv2.morphologyEx(mask_roi, cv2.MORPH_OPEN, kernel_clean)

    # 5. Pelebaran Masker yang Pas (Tidak terlalu besar agar tidak blur)
    # Pakai kernel 3x3 saja supaya presisi
    kernel_dilate = np.ones((3,3), np.uint8)
    mask_roi = cv2.dilate(mask_roi, kernel_dilate, iterations=1)

    # 6. Terapkan kembali ke masker seluruh gambar
    full_mask = np.zeros((h, w), dtype=np.uint8)
    full_mask[roi_y:h, roi_x:w] = mask_roi

    # 7. Inpainting
    # Radius 3-5 agar hasil halus tapi tidak blur melebar
    result = cv2.inpaint(img, full_mask, 5, cv2.INPAINT_TELEA)
    
    out_filename = "clean_" + os.path.basename(image_path)
    out_path = os.path.join(app.config['UPLOAD_FOLDER'], out_filename)
    cv2.imwrite(out_path, result)
    return out_filename

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({"error": "No file"}), 400
    
    file = request.files['file']
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    processed_filename = remove_watermark(filepath)
    
    return jsonify({
        "status": "success",
        "original": filename,
        "processed": processed_filename
    })

if __name__ == '__main__':
    app.run(debug=True)