# import os
# import numpy as np
# import onnxruntime as ort
# from flask import Flask, request, jsonify, render_template
# from PIL import Image

# app = Flask(__name__)

# # Muat model ONNX
# MODEL_PATH = "klasifikasi_lele.onnx"
# session = ort.InferenceSession(MODEL_PATH)
# input_name = session.get_inputs()[0].name

# # --- TAMBAHAN BARU: FUNGSI SOFTMAX ---
# def softmax(x):
#     """Fungsi untuk mengubah angka mentah menjadi probabilitas (0-1)"""
#     e_x = np.exp(x - np.max(x))
#     return e_x / e_x.sum(axis=0)

# def preprocess_image(image_file):
#     # 1. Baca gambar dan JADIKAN GRAYSCALE ('L') -> Sama seperti rgb2gray(I)
#     img = Image.open(image_file).convert('L')
    
#     # 2. Resize ke 100x100 -> Sama seperti imresize(I, [100 100])
#     img = img.resize((100, 100))
    
#     # 3. Ubah ke array numpy
#     img_array = np.array(img).astype(np.float32)
    
#     # PASTIKAN TIDAK ADA BARIS img_array = img_array / 255.0 DI SINI!
#     # Biarkan rentang pikselnya tetap 0 - 255 sesuai MATLAB.
    
#     # 4. Tambahkan dimensi agar sesuai dengan format ONNX [Batch, Channel, Height, Width]
#     img_array = np.expand_dims(img_array, axis=0) # Tambah channel (1)
#     img_array = np.expand_dims(img_array, axis=0) # Tambah batch (1)
    
#     return img_array
# @app.route('/')
# def index():
#     return render_template('index.html')

# @app.route('/predict', methods=['POST'])
# def predict():
#     if 'file' not in request.files:
#         return jsonify({'error': 'Tidak ada file'})
    
#     file = request.files['file']
#     try:
#         input_data = preprocess_image(file)
#         result = session.run(None, {input_name: input_data})
        
#         # Ambil angka mentah dari ONNX
#         raw_predictions = result[0][0]
        
#         # --- UBAH ANGKA MENTAH JADI PERSENTASE ---
#         probabilities = softmax(raw_predictions)
        
#         # Cari nilai tertinggi
#         predicted_class = int(np.argmax(probabilities))
        
#         nama_kelas = ["Ikan Lele Sehat", "Ikan Lele Tidak Sehat"] 
#         hasil_nama = nama_kelas[predicted_class]
        
#         # Cetak ke terminal CMD untuk debugging (agar Anda bisa melihat angkanya)
#         print(f"Angka Mentah: {raw_predictions}")
#         print(f"Probabilitas (Softmax): {probabilities}")
        
#         # Kirim nilai confidence yang sudah di-Softmax
#         return jsonify({'prediction': hasil_nama, 'confidence': float(np.max(probabilities))})
        
#     except Exception as e:
#         return jsonify({'error': str(e)})

# if __name__ == '__main__':
#     app.run(debug=True)
import os
import numpy as np
import onnxruntime as ort
from flask import Flask, request, jsonify, render_template, url_for
from PIL import Image

app = Flask(__name__)

# Muat model ONNX
MODEL_PATH = "klasifikasi_lele.onnx"
session = ort.InferenceSession(MODEL_PATH)
input_name = session.get_inputs()[0].name

def preprocess_image(image_file):
    # 1. Baca gambar dan jadikan Grayscale ('L')
    img = Image.open(image_file).convert('L')
    
    # 2. Resize ke 100x100
    img = img.resize((100, 100))
    
    # 3. Ubah ke array numpy (TIDAK dibagi 255.0)
    img_array = np.array(img).astype(np.float32)
    
    # 4. Tambahkan dimensi untuk [Batch, Channel, Height, Width]
    img_array = np.expand_dims(img_array, axis=0) # Tambah channel
    img_array = np.expand_dims(img_array, axis=0) # Tambah batch
    
    return img_array

@app.route('/')
def index():
    return render_template('home.html')

# @app.route('/predict', methods=['POST'])
# def predict():
#     if 'file' not in request.files:
#         return jsonify({'error': 'Tidak ada file'})
    
#     file = request.files['file']
#     try:
#         input_data = preprocess_image(file)
#         result = session.run(None, {input_name: input_data})
        
#         # Output dari ONNX SUDAH berupa probabilitas karena ada softmaxLayer di MATLAB
#         probabilities = result[0][0]
        
#         # Cari nilai tertinggi (indeks kelas)
#         predicted_class = int(np.argmax(probabilities))
        
#         # Array kelas (Pastikan urutannya sama persis dengan urutan abjad folder di MATLAB)
#         # Update array ini jika sudah menggunakan model final dengan kelas: Sehat, Aeromonas, White Spot
#         nama_kelas = ["Ikan Lele Sehat", "Ikan Lele Tidak Sehat"] 
#         hasil_nama = nama_kelas[predicted_class]
        
#         # Ambil nilai persentase confidence asli
#         confidence = float(probabilities[predicted_class])
        
#         # Cetak ke terminal CMD untuk debugging
#         print(f"Probabilitas dari ONNX: {probabilities}")
#         print(f"Prediksi: {hasil_nama} ({confidence * 100:.2f}%)")
        
#         # Kirim nilai
#         return jsonify({'prediction': hasil_nama, 'confidence': confidence})
        
#     except Exception as e:
#         return jsonify({'error': str(e)})
@app.route('/predict', methods=['POST'])
def predict():
    # Menyesuaikan dengan tag 'name="gambar"' di form HTML Anda
    if 'gambar' not in request.files: 
        return "Silakan pilih gambar terlebih dahulu"
    
    file = request.files['gambar']
    try:
        # Simpan gambar ke folder static agar bisa dirender dan ditampilkan di index.html
        filepath = os.path.join('static', file.filename)
        file.save(filepath)
        
        # Proses deteksi AI menggunakan model ONNX
        input_data = preprocess_image(filepath)
        result = session.run(None, {input_name: input_data})
        
        probabilities = result[0][0]
        predicted_class = int(np.argmax(probabilities))
        
        # Array klasifikasi dikembalikan untuk 2 kelas
        nama_kelas = ["Ikan Lele Sehat", "Ikan Lele Tidak Sehat"] 
        hasil_nama = nama_kelas[predicted_class]
        confidence = float(probabilities[predicted_class])
        
        # Arahkan ke halaman hasil (index.html) dan bawa data hasil prediksi
        return render_template('index.html', 
                               gambar_path=url_for('static', filename=file.filename), 
                               kelas=hasil_nama, 
                               akurasi=round(confidence * 100, 2))
        
    except Exception as e:
        return f"Gagal memproses gambar: {str(e)}"

if __name__ == '__main__':
    app.run(debug=True)