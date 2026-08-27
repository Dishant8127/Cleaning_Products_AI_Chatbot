# Cleaning Products AI Chatbot

AI-powered chatbot backend for [JKD Enterprises](https://jkdenterprises.in/) cleaning and housekeeping products. Built with **FastAPI**, **OpenAI GPT-4o-mini**, **ChromaDB**, and **Sentence Transformers**.

---

## Features

- **Natural Language Understanding** — Ask product questions in plain English/Hindi transliteration
- **Structured Search** — Filter by category, brand, price range, availability, rating
- **Semantic Search** — Finds products by description and use-case (no API cost — local embeddings)
- **RAG Pipeline** — Retrieved product data is injected into the LLM prompt, preventing hallucination
- **Zoho SalesIQ Ready** — `POST /api/chat` returns clean JSON consumable by any webhook
- **Auto-loaded Excel** — Product data loads automatically from `data/cleaning_product.xlsx`

---

## Project Structure

```
Cleaning_Products_AI_Chatbot/
│
├── app/
│   ├── main.py               # FastAPI app + startup logic
│   ├── api/
│   │   ├── chat.py           # POST /api/chat
│   │   └── products.py       # GET /api/products/search + filters
│   ├── services/
│   │   ├── data_loader.py    # Excel loader (singleton)
│   │   ├── product_search.py # Structured (filter) search
│   │   ├── vector_search.py  # Semantic search (ChromaDB)
│   │   ├── rag_service.py    # RAG orchestration
│   │   └── llm_service.py    # OpenAI API wrapper
│   ├── models/
│   │   └── schemas.py        # Pydantic request/response models
│   └── core/
│       └── config.py         # All settings (from .env)
│
├── data/
│   └── cleaning_product.xlsx # Source of truth (DO NOT EDIT)
│
├── vector_db/                # ChromaDB persistent store (auto-created)
├── tests/                    # pytest test suite
│
├── .env                      # Secrets (gitignored)
├── .env.example              # Template for .env
├── requirements.txt
└── run.py                    # Server launcher
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 3. Start the server

```bash
python run.py
```

Server starts at `http://localhost:8000`

---

## API Documentation

Visit **`http://localhost:8000/docs`** for interactive Swagger UI.

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| POST | `/api/chat` | AI chatbot (main endpoint) |
| GET | `/api/chat/reload` | Reload product data |
| GET | `/api/products/search` | Filter products |
| GET | `/api/products/categories` | List all categories |
| GET | `/api/products/brands` | List all brands |
| GET | `/api/products/{sku}` | Get product by SKU |

---

## Chat API

### Request

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Show me floor cleaning products under ₹500", "session_id": "user-001"}'
```

### Response

```json
{
  "answer": "Here are the floor cleaning products available under ₹500...",
  "products": [
    {
      "product_name": "...",
      "price_inr": 450.0,
      "discounted_price": 405.0,
      "availability": "In Stock",
      ...
    }
  ],
  "session_id": "user-001",
  "search_method": "hybrid"
}
```

---

## Running Tests

```bash
pytest tests/ -v
```

---

## API Cost Management

- **Embeddings**: Local `all-MiniLM-L6-v2` model — **zero API cost**
- **LLM**: `gpt-4o-mini` (cheapest OpenAI model with strong quality)
- **Token cap**: Max 5 products sent per request + 800 token response limit
- **Key safety**: API key only in `.env`, never logged or hardcoded

---

## Zoho SalesIQ Integration (Future)

The `POST /api/chat` endpoint is designed to be called directly from Zoho SalesIQ's webhook. No changes to the backend are needed — just point the webhook URL to `/api/chat`.

```
Customer → WhatsApp → Zoho SalesIQ → POST /api/chat → JSON Response → Zoho SalesIQ → Customer
```

---

## Product Data

The chatbot uses `data/cleaning_product.xlsx` as the **single source of truth**.

| Field | Type | Description |
|-------|------|-------------|
| product_id | str | Unique ID (JKD0001...) |
| product_name | str | Full product name |
| category | str | 8 main categories |
| subcategory | str | 34 subcategories |
| brand | str | 8 brands |
| price_inr | float | Base price in ₹ |
| discount_percent | int | 0–20% discount |
| size_variant | str | Product size |
| unit_type | str | Can/Bottle/Pack etc. |
| description | str | Product description |
| usage_instructions | str | How to use |
| availability | str | In Stock / Low Stock / Out of Stock |
| rating | float | 0–5 star rating |
| sku | str | Unique SKU code |
