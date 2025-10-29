import os
import fitz  # PyMuPDF
import json
import re
import nltk
from pdf2image import convert_from_path
import pytesseract
from PIL import Image

# =============================
# ⚙️ CONFIGURATION
# =============================
INPUT_FOLDER = r"pdfs "      # Folder containing your PDFs
OUTPUT_FOLDER = r"jsons_3"    # Folder to store JSON outputs

# Initialize NLTK sentence tokenizer
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

# =============================
# 🧩 TEXT CLEANING HELPERS
# =============================

def clean_text(text):
    """Normalize spaces and bullet points."""
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'•|-|▪|‣|○', '•', text)
    return text.strip()

def group_into_paragraphs(page_text):
    """Group text lines into paragraphs intelligently."""
    lines = [line.strip() for line in page_text.split("\n") if line.strip()]
    paragraphs = []
    paragraph = ""

    for line in lines:
        if re.match(r'^[•\-▪‣○]', line):
            # Treat bullet as separate paragraph
            if paragraph:
                paragraphs.append(paragraph.strip())
                paragraph = ""
            paragraphs.append(line.strip())
        else:
            # Merge continuation lines into one paragraph
            if paragraph:
                paragraph += " " + line
            else:
                paragraph = line
    if paragraph:
        paragraphs.append(paragraph.strip())
    return paragraphs

def extract_sentences(paragraph):
    """Split paragraph into sentences."""
    return nltk.sent_tokenize(paragraph)

# =============================
# 🧠 PDF EXTRACTION CORE
# =============================

def extract_text_from_pdf(pdf_path):
    """Extract text from a digital PDF using PyMuPDF."""
    doc = fitz.open(pdf_path)
    all_text = ""
    for page in doc:
        text = page.get_text("text")
        all_text += text + "\n"
    return all_text.strip()

def extract_text_with_ocr(pdf_path):
    """Extract text from a scanned PDF using OCR (pytesseract)."""
    pages = convert_from_path(pdf_path)
    all_text = ""
    for i, page in enumerate(pages, start=1):
        text = pytesseract.image_to_string(page, lang="eng")
        all_text += text + "\n"
        print(f"🧩 OCR processed page {i}/{len(pages)}")
    return all_text.strip()

def detect_if_ocr_needed(pdf_path):
    """Check if PDF has any selectable text."""
    try:
        doc = fitz.open(pdf_path)
        text_sample = ""
        for page in doc:
            text_sample = page.get_text("text").strip()
            if text_sample:
                return False  # Has text → no OCR needed
        return True  # No text at all → needs OCR
    except:
        return True

def extract_pdf_to_json(pdf_path):
    """Extract structured text (OCR or text-based) and save to JSON."""
    print(f"\n📘 Processing: {os.path.basename(pdf_path)}")

    # Detect whether OCR is needed
    use_ocr = detect_if_ocr_needed(pdf_path)
    if use_ocr:
        print("⚙️ Detected scanned PDF → Using OCR...")
        full_text = extract_text_with_ocr(pdf_path)
    else:
        print("⚙️ Detected digital/text PDF → Using PyMuPDF...")
        full_text = extract_text_from_pdf(pdf_path)

    # Fallback in case text is still empty
    if not full_text.strip():
        print("⚠️ No text detected even after OCR.")
        return None

    # Split per-page (for structure)
    doc = fitz.open(pdf_path)
    pages_data = []

    for page_num, page in enumerate(doc, start=1):
        page_text = page.get_text("text")
        if not page_text.strip() and use_ocr:
            # OCR fallback for specific empty pages
            img_page = convert_from_path(pdf_path, first_page=page_num, last_page=page_num)[0]
            page_text = pytesseract.image_to_string(img_page, lang="eng")

        clean_page_text = clean_text(page_text)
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

    # Prepare final JSON data
    output_data = {
        "file_name": os.path.basename(pdf_path),
        "total_pages": len(pages_data),
        "ocr_used": use_ocr,
        "pages": pages_data
    }

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    output_filename = os.path.splitext(os.path.basename(pdf_path))[0] + "_structured.json"
    output_path = os.path.join(OUTPUT_FOLDER, output_filename)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=4, ensure_ascii=False)

    print(f"✅ Saved structured JSON → {output_path}")
    return output_path

# =============================
# 📁 PROCESS ALL PDFs IN FOLDER
# =============================

def process_folder(input_folder):
    pdf_files = [f for f in os.listdir(input_folder) if f.lower().endswith(".pdf")]
    if not pdf_files:
        print("⚠️ No PDF files found.")
        return

    for pdf_file in pdf_files:
        pdf_path = os.path.join(input_folder, pdf_file)
        try:
            extract_pdf_to_json(pdf_path)
        except Exception as e:
            print(f"❌ Error processing {pdf_file}: {e}")

# =============================
# 🚀 MAIN EXECUTION
# =============================

if __name__ == "__main__":
    if not os.path.isdir(INPUT_FOLDER):
        print(f"❌ Invalid folder: {INPUT_FOLDER}")
    else:
        print(f"📂 Starting extraction for PDFs in: {INPUT_FOLDER}")
        process_folder(INPUT_FOLDER)
        print(f"\n🎯 All JSON files saved in: {OUTPUT_FOLDER}")
