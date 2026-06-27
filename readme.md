# 📧 Smart Gmail Agent using n8n

An AI-powered email routing workflow built with **n8n**, **Groq LLM**, **HTTP API**, and **Gmail SMTP**.

The workflow automatically classifies incoming support requests into **Customer** or **Admin** categories using an LLM, retrieves users from a REST API, filters recipients based on their roles, and forwards the request only to the appropriate users.

---

# 🚀 Features

- 🤖 AI-powered query classification using Groq LLM
- 🌐 REST API integration using HTTP Request node
- 👥 Automatic recipient selection based on user role
- 📧 Email forwarding via Gmail SMTP
- 🔗 Webhook-based API endpoint
- 🐳 Docker-based n8n deployment
- ⚡ Low-code workflow automation

---

# 🏗 Workflow Architecture

```text
                 Incoming Request
                        │
                        ▼
                Webhook Trigger
                        │
                        ▼
          Groq LLM (Query Classification)
                        │
                        ▼
         HTTP Request (Fetch Users API)
                        │
                        ▼
      JavaScript Code (Filter by Role)
                        │
                        ▼
             Gmail SMTP (Send Email)
                        │
                        ▼
            Respond to Webhook
```

---

# 🧠 Classification Logic

The workflow classifies incoming queries into one of two roles.

| Query Type | Assigned Role |
|------------|---------------|
| Product Inquiry | Customer |
| General Support | Customer |
| Sales Question | Customer |
| Billing Inquiry | Customer |
| Feature Request | Customer |
| Technical Escalation | Admin |
| System Issue | Admin |
| Security Concern | Admin |
| Data Issue | Admin |
| Integration Problem | Admin |

---

# 📂 Workflow Flow

1. User sends a POST request to the webhook.
2. Groq LLM analyzes the query.
3. The query is classified as:
   - Customer
   - Admin
4. n8n sends a GET request to:

```
https://api.escuelajs.co/api/v1/users
```

5. The API returns all users.
6. JavaScript filters users matching the predicted role.
7. Gmail SMTP sends the email only to matching users.
8. Webhook returns a success response.

---

# 📥 Sample Request

### POST

```
http://localhost:5678/webhook-test/gmail-agent
```

### Request Body

```json
{
  "query": "URGENT: Our API integration is down and affecting production systems."
}
```

---

# 📤 Sample Response

```json
{
  "status": "success",
  "message": "Email sent successfully."
}
```

---

# 📧 Sample Email

**Subject**

```
New Support Request
```

**Body**

```
Hello,

A new support request has been received.

------------------------------------
Query
------------------------------------

URGENT: Our API integration is down and affecting production systems.

------------------------------------
Category
------------------------------------

Admin

Regards,
Smart Gmail Agent
```

---

# 🛠 Technologies Used

| Technology | Purpose |
|------------|---------|
| n8n | Workflow Automation |
| Groq API | AI Query Classification |
| Llama 3 | Language Model |
| HTTP Request Node | REST API Integration |
| JavaScript Code Node | User Filtering |
| Gmail SMTP | Email Delivery |
| Docker | Containerized Deployment |
| Postman | API Testing |

---

# ⚙ Prerequisites

Before running the project, make sure you have:

- Docker
- n8n
- Groq API Key
- Gmail App Password
- Postman (optional)

---

# 🐳 Running n8n with Docker

```bash
docker run -it --rm \
  --name n8n \
  -p 5678:5678 \
  -v ~/.n8n:/home/node/.n8n \
  n8nio/n8n
```

Open

```
http://localhost:5678
```

---

# 🔑 Required Credentials

## Groq

Configure the Chat Model with:

- API Key
- Base URL

```
https://api.groq.com/openai/v1
```

Example model:

```
llama-3.3-70b-versatile
```

---

## Gmail SMTP

| Setting | Value |
|---------|-------|
| Host | smtp.gmail.com |
| Port | 587 |
| Secure | False |
| Username | Your Gmail |
| Password | Gmail App Password |

---

# 📌 API Used

The workflow fetches users from:

```
GET https://api.escuelajs.co/api/v1/users
```

Sample Response

```json
[
  {
    "id": 1,
    "email": "john@mail.com",
    "role": "customer"
  },
  {
    "id": 3,
    "email": "admin@mail.com",
    "role": "admin"
  }
]
```

---

