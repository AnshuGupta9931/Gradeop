import os
# pyrefly: ignore [missing-import]
import google.generativeai as genai
# pyrefly: ignore [missing-import]
from pdf2image import convert_from_bytes

# 1. Pull the key and check it (The Fail Fast Rule)
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY is missing! Check your .env file.")

# 2. Configure the API
genai.configure(api_key=api_key)

def process_exam_pdf(pdf_bytes: bytes) -> str:
    # Convert the PDF bytes into a list of PIL Image objects
    images = convert_from_bytes(pdf_bytes)
    
    # Initialize the correct stable model
    model = genai.GenerativeModel('gemini-2.5-flash')
    
    extracted_text = ""
    prompt = "Extract all handwritten text, including math formulas, from this image. Return ONLY the extracted text."
    
    # Loop through each page
    for image in images:
        response = model.generate_content([prompt, image])
        extracted_text += response.text + "\n\n"
        
    return extracted_text.strip()