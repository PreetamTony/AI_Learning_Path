import argparse
import json
import os
import re
import smtplib
from email.message import EmailMessage
from pathlib import Path

import requests
from dotenv import load_dotenv


def load_env():
    load_dotenv()
    env = {
        "groq_api_key": os.environ.get("GROQ_API_KEY"),
        "groq_model_name": os.environ.get("GROQ_MODEL_NAME", "llama-3.3-70b-versatile"),
        "groq_base_url": os.environ.get(
            "GROQ_BASE_URL", "https://api.groq.com/openai/v1"
        ),
        "gmail_sender": os.environ.get("GMAIL_SENDER"),
        "gmail_app_password": os.environ.get("GMAIL_APP_PASSWORD"),
        "gmail_recipient": os.environ.get("GMAIL_RECIPIENT"),
    }
    missing = [k for k, v in env.items() if not v and k != "gmail_recipient"]
    if missing:
        raise RuntimeError(
            "Missing required environment variables: " + ", ".join(missing)
        )
    return env


def load_prompt_template(template_path: Path) -> str:
    if template_path.exists():
        return template_path.read_text(encoding="utf-8")
    raise FileNotFoundError(f"Prompt template not found: {template_path}")


def build_prompt(template: str, requirement_text: str) -> str:
    return template.replace("{requirement_text}", requirement_text.strip())


def call_groq(base_url: str, api_key: str, model: str, prompt: str, max_tokens: int = 1200) -> str:
    """Call Groq OpenAI-compatible Responses API and return the textual output.

    Uses POST {base_url}/responses with payload {model, input, max_output_tokens, temperature}.
    """
    url = base_url.rstrip("/") + "/responses"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "input": prompt,
        "max_output_tokens": max_tokens,
        "temperature": 0.0,
    }
    response = requests.post(url, headers=headers, json=payload, timeout=120)
    response.raise_for_status()
    data = response.json()

    
    if isinstance(data, dict):
        if "output_text" in data and isinstance(data["output_text"], str):
            return data["output_text"]

        
        output = data.get("output") or data.get("outputs")
        if isinstance(output, list) and output:
            parts = []
            for item in output:
                
                content = item.get("content") if isinstance(item, dict) else None
                if isinstance(content, list):
                    for c in content:
                        if isinstance(c, dict) and c.get("type") in ("output_text", "text"):
                            text = c.get("text") or c.get("value")
                            if text:
                                parts.append(text)
                elif isinstance(item, str):
                    parts.append(item)
            if parts:
                return "\n".join(parts)

    return json.dumps(data, indent=2)


def sanitize_json_text(raw_text: str) -> str:
    cleaned = re.sub(r"```(?:json)?\s*", "", raw_text)
    cleaned = re.sub(r"\s*```", "", cleaned)
    cleaned = cleaned.strip()
    return cleaned


def parse_analysis_output(raw_text: str) -> dict:
    sanitized = sanitize_json_text(raw_text)
    try:
        return json.loads(sanitized)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "Failed to parse JSON output from Groq. Raw output follows:\n" + raw_text
        ) from exc


def format_summary(analysis: dict) -> str:
    sections = []
    for key, heading in [
        ("functional_requirements", "Functional Requirements"),
        ("non_functional_requirements", "Non-functional Requirements"),
        ("risks", "Risks"),
        ("assumptions", "Assumptions"),
        ("questions_to_client", "Questions to Client"),
    ]:
        items = analysis.get(key, [])
        if items:
            sections.append(f"{heading}:\n" + "\n".join(f"- {item}" for item in items))
    return "\n\n".join(sections)


def build_email_body(analysis: dict, requirement_text: str) -> dict:
    """Return a dict with `plain` and `html` email bodies.

    If `formatted_email` is provided by the model, include it as the plain text fallback.
    """
    email_plain = analysis.get("formatted_email", "")
    if not email_plain:
        parts = [
            "Dear Client,",
            "\nWe reviewed your request to extend the customer portal to support end-to-end ticket tracking. Below is a concise summary, our assumptions, and clarification questions.",
            "",
            format_summary(analysis),
            "",
            "Please review and confirm the assumptions, and provide answers to the questions so we can prepare the SRS, timeline, and estimate.",
            "\nBest regards,",
            "[Your Name]",
        ]
        email_plain = "\n".join(p for p in parts if p)

    def make_list(items):
        return "".join(f"<li>{item}</li>" for item in items)

    html_parts = [
        "<html><body>",
        "<p>Dear Client,</p>",
        "<p>We reviewed your request to extend the customer portal to support end-to-end ticket tracking. Below is a concise summary, our assumptions, and clarification questions.</p>",
    ]

    # Add sections if present
    for key, heading in [
        ("functional_requirements", "Functional Requirements"),
        ("non_functional_requirements", "Non-functional Requirements"),
        ("risks", "Risks"),
        ("assumptions", "Assumptions"),
        ("questions_to_client", "Questions to Client"),
    ]:
        items = analysis.get(key, [])
        if items:
            html_parts.append(f"<h3>{heading}</h3>")
            html_parts.append("<ul>" + make_list(items) + "</ul>")

    html_parts.append("<p>Please review and confirm the assumptions, and provide answers to the questions so we can prepare the SRS, timeline, and estimate.</p>")
    html_parts.append("<p>Best regards,<br/>[Your Name]</p>")
    html_parts.append("</body></html>")
    email_html = "\n".join(html_parts)

    return {"plain": email_plain, "html": email_html}


def send_email(
    sender: str,
    recipient: str,
    password: str,
    subject: str,
    plain_body: str,
    html_body: str = None,
):
    message = EmailMessage()
    message["From"] = sender
    message["To"] = recipient
    message["Subject"] = subject
    message.set_content(plain_body)
    if html_body:
        message.add_alternative(html_body, subtype="html")

    with smtplib.SMTP("smtp.gmail.com", 587, timeout=60) as smtp:
        smtp.ehlo()
        smtp.starttls()
        smtp.login(sender, password)
        smtp.send_message(message)


def save_json(data: dict, output_path: Path):
    output_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def save_conversation(prompt: str, raw_response: str, output_path: Path):
    output_path.write_text(
        "PROMPT:\n" + prompt + "\n\nRAW RESPONSE:\n" + raw_response,
        encoding="utf-8",
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze a requirement text and send a follow-up email using Groq API."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to the requirement text file.",
    )
    parser.add_argument(
        "--output",
        default="analysis_output.json",
        help="Path to save the structured analysis result.",
    )
    parser.add_argument(
        "--recipient",
        help="Email recipient address. Overrides GMAIL_RECIPIENT.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not send email; only generate analysis output.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    env = load_env()

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Requirement file not found: {input_path}")

    requirement_text = input_path.read_text(encoding="utf-8")
    prompt_template = load_prompt_template(Path("prompt.txt"))
    prompt = build_prompt(prompt_template, requirement_text)
    raw_response = call_groq(
        env["groq_base_url"], env["groq_api_key"], env["groq_model_name"], prompt
    )

    analysis = parse_analysis_output(raw_response)
    email_contents = build_email_body(analysis, requirement_text)

    output_path = Path(args.output)
    save_json({"analysis": analysis, "formatted_email": email_contents}, output_path)
    save_conversation(prompt, raw_response, Path("groq_conversation.txt"))

    print(f"Saved analysis output to {output_path}")
    print("Summary:\n")
    print(format_summary(analysis))
    print("\nEmail body preview (plain):\n")
    print(email_contents["plain"])
    print("\nEmail body preview (html):\n")
    print(email_contents["html"][:1000])

    if not args.dry_run:
        recipient = args.recipient or env.get("gmail_recipient")
        if not recipient:
            raise RuntimeError("No email recipient configured. Set GMAIL_RECIPIENT or use --recipient.")
        send_email(
            env["gmail_sender"],
            recipient,
            env["gmail_app_password"],
            "Requirement Analysis — Clarifications & Assumptions",
            email_contents["plain"],
            email_contents.get("html"),
        )
        print(f"Email sent to {recipient}")
    else:
        print("Dry run enabled: no email sent.")


if __name__ == "__main__":
    main()
