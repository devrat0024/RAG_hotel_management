import fitz  # PyMuPDF
import os
import re
import json
from tqdm import tqdm

# =============================
# CONFIG
# =============================
PDF_FOLDER = "pdfs "
OUTPUT_FOLDER = "data_filtered_paragraphs"

# =============================
# FILTERING UTILITIES
# =============================
def clean_paragraph(text):
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def is_valid_paragraph(para):
    """Keep only meaningful, content-rich paragraphs."""
    if not para:
        return False
    if len(para.split()) < 40:  # too short = header or junk
        return False

    # Filter by unwanted patterns
    bad_patterns = [
        r'^(strength|weakness|area|specific comment|conclusion|reference|table|figure)',
        r'^\d+[\.\)]',  # numbered points
        r'^\*',          # footnotes
        r'^doi:', r'^http', r'^copyright', r'^©'
    ]
    for pattern in bad_patterns:
        if re.match(pattern, para.strip().lower()):
            return False

    # Filter keywords that usually mark non-informative sections
    bad_keywords = ['author', 'affiliation', 'email', 'correspondence', 'acknowledgment',
                    'references', 'figure', 'table', 'supplementary', 'weakness', 'strength']
    if any(b in para.lower() for b in bad_keywords):
        return False

    return True


# =============================
# MAIN EXTRACTION FUNCTION
# =============================
def extract_informative_paragraphs(pdf_path):
    doc = fitz.open(pdf_path)
    file_name = os.path.basename(pdf_path)
    abs_path = os.path.abspath(pdf_path)

    paragraphs = []

    for page in doc:
        text = page.get_text("text")
        raw_paragraphs = re.split(r'\n\s*\n', text)
        for raw_p in raw_paragraphs:
            para = clean_paragraph(raw_p)
            if is_valid_paragraph(para):
                paragraphs.append(para)
    doc.close()

    return {
        "file_name": file_name,
        "pdf_path": abs_path,
        "informative_paragraphs": paragraphs
    }


# =============================
# PROCESS ALL PDFS
# =============================
def process_all_pdfs():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    pdf_files = [f for f in os.listdir(PDF_FOLDER) if f.lower().endswith(".pdf")]

    if not pdf_files:
        print(f"⚠️ No PDF files found in {PDF_FOLDER}")
        return

    for pdf_file in tqdm(pdf_files, desc="Extracting informative paragraphs"):
        pdf_path = os.path.join(PDF_FOLDER, pdf_file)
        result = extract_informative_paragraphs(pdf_path)

        output_file = os.path.join(
            OUTPUT_FOLDER, pdf_file.replace(".pdf", "_info.json")
        )
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=4, ensure_ascii=False)

        print(f"✅ {pdf_file}: {len(result['informative_paragraphs'])} informative paragraphs extracted.")

    print(f"\n🎯 All PDFs processed. Clean informational paragraphs saved in: {OUTPUT_FOLDER}")


if __name__ == "__main__":
    process_all_pdfs()
