This project is a Streamlit-based AI tool that uses NLP and Computer Vision to analyze radiology and pathology data. It can summarize medical reports, extract key entities like diseases and organs, and anonymize sensitive details. The imaging module processes chest X-rays with deep learning to identify abnormalities and provide probability scores. A fusion layer combines text and image insights to produce a final risk assessment with confidence percentage. The app supports single and batch analysis via CSV uploads and offers an interactive interface. It is designed for educational and research purposes only, not clinical use.



Medical Report AI Assistant

A Streamlit app that:
- Summarizes radiology/pathology reports
- Extracts medical entities
- Analyzes chest X-rays
- Combines text + image to estimate risk level


 This is a **demo project** – not for real medical use.

## 🚀 How to Run


1. Clone the repo:

   ```bash
   git clone https://github.com/<your-username>/MedicalReportAI.git
   cd MedicalReportAI

2. Install dependencies:

	pip install -r requirements.txt


3. Run the app:

	streamlit run medical_app.py




