# Architecture Diagram

```mermaid
flowchart LR
    A[Requirement Text File] --> B[Python Script]
    B --> C[Groq API]
    C --> D[Structured Analysis JSON]
    B --> E[Gmail SMTP]
    E --> F[Client Inbox]
    B --> G[Local Output Files]

    subgraph Environment
      H[.env with secrets]
    end
    H --> B
```

## Architecture Overview

- The application reads a requirement file from disk.
- It uses a prompt template to ask the Groq model to perform requirement analysis.
- The model returns a structured JSON result with requirements, risks, assumptions, questions, and a formatted email.
- The application saves the JSON result locally and sends the formatted email via Gmail SMTP.
- Environment variables are stored in `.env` and excluded from source control via `.gitignore`.
