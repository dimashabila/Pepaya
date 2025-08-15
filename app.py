from flask import Flask, request, render_template, redirect, url_for, jsonify, g, make_response
import numpy as np
import joblib
import json
import difflib
from pathlib import Path
import uuid
from PIL import Image
import google.generativeai as genai
from werkzeug.utils import secure_filename
import os
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.efficientnet import preprocess_input

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
last_error = None

# === PATH & MODEL ===
MODEL_PATH = Path(__file__).parent / 'model' / 'knn_model1.pkl'
LABEL_PATH = Path(__file__).parent / 'model' / 'label1.json'
FAQ_PATH = Path(__file__).parent / 'static' / 'faq_pepaya.json'

# === LOAD MODEL ===
model = joblib.load(MODEL_PATH)
with open(LABEL_PATH, 'r') as f:
    label_dict = {int(k): v for k, v in json.load(f).items()}

# === LOAD FAQ ===
try:
    with open(FAQ_PATH, 'r', encoding='utf-8') as f:
        FAQ_DATA = json.load(f)
except:
    FAQ_DATA = []

# === DESKRIPSI PENYAKIT ===
deskripsi_penyakit = {
    "Sehat": "Daun pepaya dalam kondisi sehat umumnya berwarna hijau segar, bebas dari bercak, kerutan, atau perubahan warna yang mencurigakan. Permukaan daun rata, tulang daun terlihat jelas, dan tidak terdapat tanda serangan hama maupun infeksi penyakit. Daun sehat mampu menjalankan proses fotosintesis secara optimal sehingga mendukung pertumbuhan tanaman dan produksi buah.",
    "Antraknosa": "Antraknosa adalah penyakit pada daun pepaya yang disebabkan oleh jamur Colletotrichum gloeosporioides. Penyakit ini ditandai dengan munculnya bercak kecil berwarna cokelat tua atau hitam pada permukaan daun yang kemudian membesar, sering kali berbentuk tidak beraturan dengan tepi yang jelas. Pada kondisi parah, bercak dapat menyebabkan jaringan daun mati, mengering, dan rontok. Antraknosa dapat menyebar cepat terutama pada cuaca lembap atau saat musim hujan.",
    "Blackspot": "Blackspot adalah penyakit pada daun pepaya yang disebabkan oleh jamur Asperisporium caricae. Penyakit ini ditandai dengan munculnya bercak kecil berwarna hitam atau cokelat gelap pada permukaan daun. Bercak dapat menyebar dan menyebabkan daun menguning, mengering, serta rontok.",
    "Keriting Daun": "Keriting daun pada daun pepaya disebabkan oleh infeksi Papaya leaf curl virus (PaLCuV). Virus ini ditularkan melalui serangga vektor utama, yaitu kutu kebul (Bemisia tabaci). Gejala yang muncul yaitu daun menggulung atau mengeriting, ukuran daun mengecil, serta warna daun berubah menjadi hijau pucat atau kekuningan. Infeksi yang parah dapat menghambat pertumbuhan tanaman dan menurunkan kemampuan fotosintesis."
}

# === LLM SETUP (GEMINI) ===
genai.configure(api_key="AIzaSyC-Q62MmzzzrluskpN4goRivdBDowLhYvM")
gemini_model = genai.GenerativeModel("gemini-2.0-flash")

# SIMPAN CHAT SESSION PER USER
chat_histories = {}
session_last_reply = {}

# === PROMPT SISTEM ===
SYSTEM_PROMPT = """
Anda adalah pakar penyakit daun pepaya. Fokus hanya pada 4 kondisi berikut:
1. Sehat
2. Antraknosa
3. Blackspot
4. Keriting Daun

Jangan menjawab pertanyaan di luar 4 topik tersebut. Tolak jika pertanyaan tidak relevan.

Gaya jawaban:
- Jawaban boleh dalam bentuk paragraf untuk penjelasan umum seperti "apa itu", "penyebab", atau "pengertian".
- Jika pertanyaan memerlukan penjabaran langkah atau poin-poin tindakan, gunakan *bullet point* untuk memisahkan poin penting.
- *Bullet point* hanya digunakan sebagai penanda **judul poin utama**, contoh: `* Gejala:`.
- Penjelasan untuk setiap bullet point harus berada di baris berikutnya, tidak dalam satu baris dengan judul bullet-nya.
- Penjelasan bisa mencakup istilah ilmiah dan nama latin, gunakan penekanan *italic* jika perlu (contoh: *Asperisporium caricae*).
- Hindari penggunaan numbering (1., 2., dst) dan jenis bullet lain seperti `-`, `•`, atau simbol lain.
- Jawaban harus tetap ilmiah, padat, dan mudah dipahami oleh pengguna awam.

* Contoh:
Blackspot adalah penyakit yang menyerang daun pepaya dan ditandai oleh bercak hitam kecil yang dapat berkembang menjadi lubang.

* Gejala:
Munculnya bercak hitam atau coklat tua pada permukaan daun, kadang dikelilingi halo kuning.

* Penyebab:
Disebabkan oleh jamur *Asperisporium caricae*.

Gunakan gaya yang natural, mengalir, dan tetap informatif.
"""

# === COOKIE HANDLER ===
@app.before_request
def assign_user():
    user_id = request.cookies.get('user_id')
    if not user_id:
        user_id = str(uuid.uuid4())
    g.user_id = user_id

@app.after_request
def store_user_cookie(response):
    if not request.cookies.get('user_id'):
        response.set_cookie('user_id', g.user_id)
    return response

# === CEK TOPIK RELEVAN ===
def is_topic_relevant(user_input, last_reply, chat_session):
    prompt = (
        "Kita sedang membahas penyakit daun pepaya: Sehat, Antraknosa, Blackspot, atau Keriting Daun.\n"
        f"Jawaban sebelumnya:\n{last_reply}\n\n"
        f"Pertanyaan berikut:\n{user_input}\n\n"
        "Apakah pertanyaan ini masih relevan atau lanjutan dari jawaban tersebut? Jawab hanya dengan 'ya' atau 'tidak'."
    )
    try:
        response = chat_session.send_message(prompt)
        return "ya" in response.text.strip().lower()
    except Exception as e:
        print(f"❌ ERROR (relevance check): {e}")
        return False

# === CARI DI FAQ ===
def get_answer_from_faq(question):
    questions = [item['q'] for item in FAQ_DATA]
    best_match = difflib.get_close_matches(question.lower(), questions, n=1, cutoff=0.8)
    if best_match:
        for item in FAQ_DATA:
            if item['q'].lower() == best_match[0].lower():
                return item['a']
    return None

# === EKSTRAKSI FITUR GAMBAR ===
IMG_SIZE = (224, 224)
feature_extractor = EfficientNetB0(include_top=False, weights='imagenet', pooling='avg', input_shape=(224, 224, 3))

def extract_feature(image):
    image = image.resize(IMG_SIZE).convert('RGB')
    img_array = img_to_array(image)
    img_array = preprocess_input(np.expand_dims(img_array, axis=0))
    features = feature_extractor.predict(img_array, verbose=0).flatten()
    return features.reshape(1, -1)

# === CHAT ROUTE ===
@app.route("/chat", methods=["POST"])
def handle_chat():
    try:
        user_input = request.json.get("message", "").strip()
        if not user_input:
            return jsonify({"reply": "Input tidak ditemukan."})

        # Buat sesi chat per user jika belum ada
        if g.user_id not in chat_histories:
            chat_histories[g.user_id] = gemini_model.start_chat(history=[])
            chat_histories[g.user_id].send_message(SYSTEM_PROMPT)

        chat_session = chat_histories[g.user_id]
        last_bot_reply = session_last_reply.get(g.user_id)

        # Cek relevansi jika sudah ada balasan sebelumnya
        if last_bot_reply:
            is_relevant = is_topic_relevant(user_input, last_bot_reply, chat_session)
            if not is_relevant:
                return jsonify({"reply": "Pertanyaan di luar topik. Saya hanya menjawab tentang Sehat, Antraknosa, Blackspot, atau Keriting Daun."})

        jawaban_faq = get_answer_from_faq(user_input)
        if jawaban_faq:
            return jsonify({"reply": jawaban_faq})

        response = chat_session.send_message(user_input)
        reply = response.text.strip()
        session_last_reply[g.user_id] = reply

        if not reply or "maaf" in reply.lower() or len(reply) < 10:
            fallback_prompt = (
                f"Pertanyaan: {user_input}\n\n"
                "Berikan penjelasan lengkap, padat, dan mudah dipahami tentang topik di atas.\n"
                "Jika cocok, boleh gunakan paragraf untuk pengantar atau definisi.\n"
                "Jika perlu memisahkan informasi penting seperti gejala, penyebab, atau pengendalian, gunakan *bullet point* hanya untuk judul poin utama. Contoh:\n"
                "* Gejala:\nPenjelasan di baris berikutnya, tidak satu baris dengan bullet.\n"
                "Jangan gunakan bullet jenis lain seperti '-', numbering, atau gaya bebas.\n"
                "Sertakan istilah ilmiah dan beri *italic* untuk nama latin seperti *Asperisporium caricae*."
            )
            response = chat_session.send_message(fallback_prompt)
            reply = response.text.strip()
            session_last_reply[g.user_id] = reply

        return jsonify({"reply": reply})
    except Exception as e:
        print(f"❌ ERROR: {e}")
        return jsonify({"reply": f"Terjadi kesalahan: {e}"})

# === ROUTE UTAMA ===
@app.route('/')
def home_page():
    return render_template('home.html')

@app.route('/predict', methods=['GET'])
def predict_page():
    global last_error
    error = last_error
    last_error = None
    return render_template('predict.html', last_error=error)

@app.route('/predict', methods=['POST'])
def predict_result():
    global last_error
    last_error = None

    if 'file' not in request.files:
        last_error = "Tidak ada file yang dikirim."
        return redirect(url_for('predict_page'))

    file = request.files['file']
    if not file.filename:
        last_error = "Nama file kosong."
        return redirect(url_for('predict_page'))

    try:
        filename = secure_filename(file.filename)
        save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        file.save(save_path)

        image = Image.open(save_path)
        features = extract_feature(image)
        prediction_index = model.predict(features)[0]
        label_key = label_dict.get(prediction_index, f"Label tidak diketahui: {prediction_index}")

        allowed_labels = ["sehat", "antraknosa", "blackspot", "keriting-daun"]
        if label_key not in allowed_labels:
            last_error = "Gambar tidak dikenali sebagai daun pepaya yang valid. Silakan unggah gambar daun pepaya dari dekat."
            return redirect(url_for('predict_page'))

        display_label_map = {
            "sehat": "Sehat",
            "antraknosa": "Antraknosa",
            "blackspot": "Blackspot",
            "keriting-daun": "Keriting Daun"
        }

        prediction_label = display_label_map.get(label_key, label_key.title())
        description = deskripsi_penyakit.get(prediction_label, "Deskripsi tidak tersedia.")

        return render_template('hasil.html', prediction=prediction_label, description=description, preview_path=f'uploads/{filename}')
    except Exception as e:
        last_error = f"Terjadi kesalahan: {str(e)}"
        return redirect(url_for('predict_page'))

if __name__ == '__main__':
    app.run(debug=True)