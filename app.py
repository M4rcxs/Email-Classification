import os, re
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from PyPDF2 import PdfReader
import nltk
from transformers import pipeline, AutoTokenizer

# Baixar pacotes NLTK necessários
nltk_packages = ["stopwords", "punkt"]
for pkg in nltk_packages:
    try:
        nltk.data.find(f"corpora/{pkg}")
    except:
        nltk.download(pkg)

app = Flask(__name__, static_folder='static', static_url_path='/static')
CORS(app)

# Carregar modelo treinado
classifier = pipeline(
    "text-classification",
    model="./trained_model",
    tokenizer=AutoTokenizer.from_pretrained("./trained_model"),
    return_all_scores=True
)

# Função para extrair texto de PDFs
def extract_text_from_pdf(file_stream):
    try:
        reader = PdfReader(file_stream)
        text = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(text)
    except:
        return ""

# Pré-processamento básico do texto
def preprocess_text(text):
    t = text.lower()
    t = re.sub(r'\s+', ' ', t)
    t = re.sub(r'\S+@\S+', ' ', t)   # remover emails
    t = re.sub(r'http\S+', ' ', t)   # remover URLs
    return t.strip()

# Classificação usando apenas o modelo treinado
def classify_email(text):
    res = classifier(text)
    scores = {r['label']: r['score'] for r in res[0]}
    if scores.get('LABEL_1',0) >= scores.get('LABEL_0',0):
        return "Produtivo", float(scores.get('LABEL_1',0))
    else:
        return "Improdutivo", float(scores.get('LABEL_0',0))

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    email_text = None
    # Se veio arquivo
    if 'file' in request.files and request.files['file'].filename != '':
        f = request.files['file']
        name = f.filename.lower()
        if name.endswith('.pdf'):
            email_text = extract_text_from_pdf(f.stream)
        elif name.endswith('.txt'):
            email_text = f.read().decode('utf-8', errors='ignore')
        else:
            return jsonify({"error":"Formato não suportado"}), 400

    # Se veio texto direto
    if not email_text:
        email_text = request.form.get('email_text','').strip()
    if not email_text:
        return jsonify({"error":"Nenhum texto fornecido"}), 400

    preproc = preprocess_text(email_text)
    cat, conf = classify_email(preproc)

    # Sugestão de resposta
    if cat == "Produtivo":
        suggested = (
            "Olá,\n\nRecebemos sua mensagem e já estamos verificando. "
            "Por favor, envie mais detalhes (nº do caso, prints ou arquivos) se possível, "
            "para agilizar o atendimento.\n\nAtenciosamente,\nEquipe de Suporte"
        )
    else:
        suggested = (
            "Olá,\n\nAgradecemos sua mensagem! No momento não é necessária nenhuma ação. "
            "Se precisar de algo específico, estamos à disposição.\n\nAtenciosamente,\nEquipe"
        )

    return jsonify({"category": cat, "confidence": conf, "suggested_reply": suggested})

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
