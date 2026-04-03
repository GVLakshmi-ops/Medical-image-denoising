# Medical Image Denoising System 🏥

A modular Python desktop application that reduces noise in medical 
images — X-rays, CT scans, MRI slices, and dental radiographs — 
using classical spatial domain filtering algorithms, while preserving 
the diagnostic details that clinicians depend on.

The system applies three denoising filters, evaluates performance 
using four objective quality metrics, and integrates an AI diagnostic 
module powered by the Groq API (Llama-4 Scout) that generates 
hypothetical educational analyses of the processed images.

---

## Features

- Three denoising filters: Gaussian, Median, Salt-and-Pepper
- Side-by-side comparison of original vs denoised image
- Quality metrics: PSNR, SSIM, Noise Reduction %, Sharpness Change
- AI-powered educational diagnostic suggestion (Groq API)
- Clean Tkinter GUI with three screens: Menu, Processing, Results
- Save denoised image as PNG or JPEG
- Supports PNG, JPG, BMP, TIFF input formats

---

## Project Structure

meddenoise/
├── app.py            # Main GUI application — entry point
├── filters.py        # Gaussian, Median, Salt-and-Pepper algorithms
├── metrics.py        # PSNR, SSIM, Noise Reduction, Sharpness
├── ai_diagnosis.py   # Groq API integration
└── requirements.txt  # Dependencies

---

## Installation

1. Clone the repository
   git clone https://github.com/YOUR_USERNAME/medical-image-denoising.git
   cd medical-image-denoising

2. Install dependencies
   pip install -r requirements.txt

3. Add your Groq API key
   Open ai_diagnosis.py and replace YOUR_KEY_HERE on line 3:
   API_KEY = "your_groq_api_key_here"

4. Run the application
   python app.py

---

## Requirements

- Python 3.11+
- numpy
- Pillow
- scipy
- Groq API key (free at console.groq.com)

---

## How It Works

1. Upload any medical image (X-ray, MRI, CT, dental scan)
2. Select a denoising filter
3. View side-by-side results with quality metrics
4. Read the AI educational analysis of the denoised image

---

## Dataset

Tested on 120 dental periapical X-ray images from the
Kaggle Dental Radiography Dataset.
Average results with Median Filter:
- PSNR: 31.14 dB
- SSIM: 0.941
- Processing time: < 0.01 seconds per image

---

## Disclaimer

The AI diagnostic output is hypothetical and educational only.
It does NOT constitute medical advice or clinical diagnosis.
Always consult a qualified radiologist or physician.

---

## Tech Stack

Python | NumPy | SciPy | Pillow | Tkinter | Groq API | Llama-4 Scout

---	
