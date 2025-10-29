import os
import fitz
import json
import re
import nltk
from pdf2image import convert_from_path
import pytesseract
from PIL import Image

# =============================
# ⚙️ CONFIG
# =============================
INPUT_FOLDER = r"pdfs "
OUTPUT_FOLDER = r"jsons_4"

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

# =============================
# 🧩 HELPERS
# =============================
def clean_text(text):
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'•|-|▪|‣|○', '•', text)
    return text.strip()

def group_into_paragraphs(page_text):
    lines = [line.strip() for line in page_text.split("\n") if line.strip()]
    paragraphs = []
    paragraph = ""
    for line in lines:
        if re.match(r'^[•\-▪‣○]', line):
            if paragraph:
                paragraphs.append(paragraph.strip())
                paragraph = ""
            paragraphs.append(line.strip())
        else:
            paragraph = f"{paragraph} {line}".strip() if paragraph else line
    if paragraph:
        paragraphs.append(paragraph.strip())
    return paragraphs

def extract_sentences(paragraph):
    return nltk.sent_tokenize(paragraph)

# =============================
# 🧠 EXTRACTOR (with per-page OCR fallback)
# =============================
def extract_pdf_to_json(pdf_path):
    file_name = os.path.basename(pdf_path)
    print(f"\n📘 Processing: {file_name}")

    if not os.path.exists(pdf_path) or os.path.getsize(pdf_path) == 0:
        raise ValueError("Empty or missing file")

    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        raise RuntimeError(f"Cannot open PDF: {e}")

    pages_data = []
    total_pages = len(doc)

    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        if not text:
            print(f"⚠️ Page {page_num}: Empty → using OCR fallback.")
            try:
                img_page = convert_from_path(pdf_path, first_page=page_num, last_page=page_num, dpi=200)[0]
                text = pytesseract.image_to_string(img_page, lang="eng").strip()
            except Exception as e:
                print(f"❌ OCR failed on page {page_num}: {e}")
                text = ""

        clean_page_text = clean_text(text)
        paragraphs = group_into_paragraphs(clean_page_text)
        page_info = {
            "page_number": page_num,
            "total_paragraphs": len(paragraphs),
            "paragraphs": []
        }
        for para in paragraphs:
            sentences = extract_sentences(para)
            page_info["paragraphs"].append({
                "paragraph_text": para,
                "total_sentences": len(sentences),
                "sentences": sentences
            })
        pages_data.append(page_info)

    output_data = {
        "file_name": file_name,
        "total_pages": total_pages,
        "pages_extracted": sum(1 for p in pages_data if p["total_paragraphs"] > 0),
        "pages": pages_data
    }

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    output_path = os.path.join(OUTPUT_FOLDER, os.path.splitext(file_name)[0] + "_structured.json")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=4, ensure_ascii=False)

    print(f"✅ Saved → {output_path}")
    return output_path

# =============================
# 🚀 MAIN PROCESSOR
# =============================
def process_folder(input_folder):
    pdf_files = [f for f in os.listdir(input_folder) if f.lower().endswith(".pdf")]
    if not pdf_files:
        print("⚠️ No PDF files found.")
        return

    success, failed = [], []

    for pdf_file in pdf_files:
        pdf_path = os.path.join(input_folder, pdf_file)
        try:
            extract_pdf_to_json(pdf_path)
            success.append(pdf_file)
        except Exception as e:
            failed.append((pdf_file, str(e)))
            print(f"❌ Failed: {pdf_file} → {e}")
            continue

    print("\n================ SUMMARY ================")
    print(f"✅ Successfully processed: {len(success)} PDFs")
    print(f"❌ Failed: {len(failed)} PDFs\n")

    if failed:
        print("❗ Failed Files:")
        for f, err in failed:
            print(f" - {f}: {err}")

    print("=========================================")

if __name__ == "__main__":
    if not os.path.isdir(INPUT_FOLDER):
        print(f"❌ Invalid folder: {INPUT_FOLDER}")
    else:
        print(f"📂 Starting extraction for PDFs in: {INPUT_FOLDER}")
        process_folder(INPUT_FOLDER)
        print(f"\n🎯 All JSON files saved in: {OUTPUT_FOLDER}")
