import fitz  # PyMuPDF
import os
import json
from tqdm import tqdm

# =============================
# CONFIG
# =============================
PDF_FOLDER = "pdfs "
OUTPUT_FOLDER = "data_line_level"

# =============================
# STEP 1 — EXTRACT LINES + METADATA
# =============================
def extract_lines_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    pdf_data = []
    file_name = os.path.basename(pdf_path)
    abs_path = os.path.abspath(pdf_path)

    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text")
        lines = text.split("\n")

        for line_num, line in enumerate(lines, start=1):
            clean_line = " ".join(line.strip().split())
            if not clean_line:  # skip empty lines
                continue

            pdf_data.append({
                "file_name": file_name,
                "pdf_path": abs_path,
                "page_number": page_num,
                "line_number": line_num,
                "line_text": clean_line
            })
    doc.close()
    return pdf_data

# =============================
# STEP 2 — PROCESS ALL PDFs
# =============================
def process_all_pdfs():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    all_files = [f for f in os.listdir(PDF_FOLDER) if f.lower().endswith(".pdf")]

    if not all_files:
        print("⚠️ No PDF files found in", PDF_FOLDER)
        return

    for file in tqdm(all_files, desc="Extracting PDFs"):
        pdf_path = os.path.join(PDF_FOLDER, file)
        extracted = extract_lines_from_pdf(pdf_path)

        output_path = os.path.join(
            OUTPUT_FOLDER, file.replace(".pdf", "_lines.json")
        )
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(extracted, f, indent=4, ensure_ascii=False)

        print(f"✅ Saved {len(extracted)} lines → {output_path}")

    print("\n🎯 All PDFs processed. Line-level JSONs saved in:", OUTPUT_FOLDER)


if __name__ == "__main__":
    process_all_pdfs()
