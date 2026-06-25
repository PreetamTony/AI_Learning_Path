# Medical Research System: Workflow vs Agent

## 📌 Overview

This project demonstrates the difference between a **traditional workflow** and an **LLM-powered agent** using a Medical Research Assistant.

The system answers medical research queries using external tools such as:

- PubMed
- Clinical Trials API
- Drug Interaction Checker
- Medical Guidelines

The same problem is solved in two different ways:

1. Workflow (Fixed Execution)
2. Agent (Dynamic Decision Making)

The objective is to understand when deterministic workflows are preferable and when autonomous AI agents provide more value.

---

# Architecture

```
                    User Query
                        │
          ┌─────────────┴─────────────┐
          │                           │
          ▼                           ▼
     Workflow Engine             AI Agent
          │                           │
 Fixed Sequence               LLM Planning
          │                           │
 Execute All Steps          Decide Required Tools
          │                           │
     Generate Answer       Execute Selected Tools
          │                           │
          └─────────────┬─────────────┘
                        ▼
                 Final Response
```

---

# Workflow Approach

The workflow follows a fixed sequence.

```
User Query
      │
      ▼
Parse Query
      │
      ▼
Search PubMed
      │
      ▼
Analyze Articles
      │
      ▼
Generate Summary
      │
      ▼
Clinical Recommendations
      │
      ▼
Return Result
```

## Characteristics

- Predictable
- Deterministic
- Same execution every time
- Easy to debug
- Suitable for standardized processes

### Example

Input

```
Latest treatment for diabetes
```

Execution

```
Step 1 → Parse Query

↓

Step 2 → Search PubMed

↓

Step 3 → Analyze Articles

↓

Step 4 → Generate Summary

↓

Step 5 → Recommendations
```

Regardless of the query, every step executes.

---

# Agent Approach

Instead of following predefined steps, the LLM acts as a planner.

It reasons about:

- What information is needed?
- Which tool should be used?
- Is additional evidence required?
- Is enough information collected?

Example

```
User Query

↓

LLM Thinks

↓

Should I search PubMed?

↓

Need Clinical Trials?

↓

Need Drug Interaction Checker?

↓

Need Medical Guidelines?

↓

Generate Final Answer
```

Unlike the workflow, the agent decides which tools are necessary.

---

# Available Tools

| Tool | Purpose |
|-------|----------|
| PubMed Search | Search medical research papers |
| Article Details | Retrieve article information |
| Clinical Trials | Find ongoing studies |
| Drug Interaction Checker | Detect medication conflicts |
| Medical Guidelines | Retrieve treatment recommendations |

---

# Workflow Execution

```
Query

↓

Parse Query

↓

Search PubMed

↓

Analyze Results

↓

Generate Summary

↓

Generate Recommendations

↓

Output
```

---

# Agent Execution

```
Query

↓

LLM Planning

↓

Select Tool

↓

Execute Tool

↓

Evaluate Result

↓

Need More Information?

Yes → Use Another Tool

No → Final Answer
```

---

# Comparison

| Feature | Workflow | Agent |
|----------|----------|-------|
| Decision Making | Fixed | Dynamic |
| Steps | Predefined | LLM decides |
| Flexibility | Low | High |
| Predictability | High | Medium |
| Efficiency | Executes all steps | Executes only required tools |
| Complexity | Low | High |
| Cost | Lower | Higher |
| Adaptability | Poor | Excellent |

---

# Advantages of Workflow

- Simple implementation
- Easy maintenance
- Reliable execution
- Consistent output
- Suitable for compliance-heavy environments
- Easier testing

---

# Advantages of Agent

- Adapts to different queries
- Uses only relevant tools
- Supports multi-step reasoning
- Better for research
- Can solve unknown problems
- More intelligent behavior

---

# When to Use Workflow

Choose a workflow when:

- Business process is fixed
- Compliance is important
- Every step must execute
- Predictability is required
- Performance is critical

Examples

- Loan Approval
- Payroll Processing
- Student Registration
- Insurance Claims
- Order Processing

---

# When to Use an Agent

Choose an AI Agent when:

- Problems vary
- Tool selection depends on context
- Multiple reasoning steps are required
- Information must be gathered dynamically

Examples

- Medical Research
- Legal Assistant
- AI Coding Assistant
- Customer Support Copilot
- Travel Planner

---

# Justification

This project demonstrates that **Workflows** and **Agents** are complementary rather than competing approaches.

The **Workflow** guarantees that every query follows the same validated sequence of operations, making it ideal for regulated or repetitive tasks.

The **Agent**, however, introduces intelligence by allowing the LLM to decide which tools to invoke based on the user's intent. Instead of executing unnecessary operations, it dynamically selects the most relevant APIs and reasoning steps, producing more context-aware and efficient responses.

In this medical research system:

- The **Workflow** always performs query parsing, PubMed search, article analysis, summarization, and recommendations.

- The **Agent** first analyzes the user's request and may choose only the required tools (e.g., PubMed, Clinical Trials, Drug Interactions, or Medical Guidelines) before generating a response.

This comparison highlights the trade-off between **predictability** and **adaptability**.

---

# Technologies Used

- Python
- Groq LLM
- PubMed API
- ClinicalTrials.gov API
- Requests
- JSON
- dotenv

---

# Project Structure

```
medical-research-system/
│
├── app.py
├── workflow.py
├── agent.py
├── tools.py
├── config.py
├── .env
├── requirements.txt
└── README.md
```

---

# Conclusion

This project illustrates how the same business problem can be solved using two architectural paradigms:

- **Workflow** for deterministic, repeatable processes.
- **Agent** for adaptive, reasoning-based decision making.

Understanding the strengths and limitations of both approaches enables developers to design AI systems that are reliable, scalable, and appropriate for real-world use cases.