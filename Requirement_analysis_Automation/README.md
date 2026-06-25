# Requirement Analysis Automation

This repository contains a Python automation application that reads a client requirement email, uses Groq API to analyze it, extracts key artifacts, and sends a formatted response email.

## What it does
- Reads a requirement text file
- Sends the requirement to Groq's `llama-3.3-70b-versatile` model
- Extracts:
  - Functional Requirements
  - Non-functional Requirements
  - Risks
  - Assumptions
  - Questions to Client
- Builds a professional email body
- Sends the email through Gmail SMTP

## Files
- `requirement_analysis.py` - main automation script
- `prompt.txt` - high-quality prompt template for Groq
- `sample_requirement.txt` - sample input requirement email
- `.env` - environment variables for Groq and Gmail credentials
- `requirements.txt` - Python dependencies
- `architecture.md` - system architecture diagram and description
- `README.md` - this file

## Setup
1. Create a Python virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

2. Confirm `.env` contains your Groq API key and Gmail app password.

## Usage

```bash
python3 requirement_analysis.py --input sample_requirement.txt --output analysis_output.json
```

To send to a different recipient:

```bash
python3 requirement_analysis.py --input sample_requirement.txt --output analysis_output.json --recipient other@example.com
```

## Deliverables
- `prompt.txt` — prompt used for LLM
- `requirement_analysis.py` — Python script
- `sample_requirement.txt` — sample input
- `analysis_output.json` — sample output (generated after run)
- `groq_conversation.txt` — model prompt and raw response
- `architecture.md` — architecture diagram and explanation
