# AI Coding Prompt: Cleaning Products Chatbot

## Project Overview

I want you to build a complete AI-powered chatbot for cleaning and housekeeping products.

The chatbot should answer customer questions based on product information available in an Excel file that already exists inside my project folder.

The Excel file is the main source of truth for product information.

The chatbot should eventually be integrated with Zoho SalesIQ, and Zoho SalesIQ will be connected to WhatsApp. For now, focus on building and testing the chatbot backend locally.

Product website for business context:

https://jkdenterprises.in/

Zoho SalesIQ:

https://www.zoho.com/salesiq/

---

# Important Instructions

Do not assume the structure or column names of my Excel file.

First, inspect the project folder and identify the Excel file.

Then:

1. Read the Excel file.
2. Analyze all available sheets.
3. Identify all columns.
4. Understand the meaning of the available product fields.
5. Use the actual Excel structure to build the chatbot.
6. Do not require me to manually change the Excel column names unless absolutely necessary.
7. Create a flexible data-processing layer that can work with the available columns.

The Excel file is the primary source of truth.

Do not invent products, prices, categories, descriptions, or other product information.

---

# Main Project Goal

Build an AI chatbot that can answer questions such as:

- What products do you have?
- Do you have floor cleaning products?
- What is the price of a specific product?
- Show me products below a certain price.
- Which product is suitable for bathroom cleaning?
- I need something for cleaning glass.
- Which product is suitable for hotels or offices?
- Show products from a specific category.
- Tell me more about a specific product.
- Compare available products when enough information exists.

The chatbot should understand natural language and search the product data intelligently.

---

# Expected Project Workflow

The chatbot should work like this:

```text
User Question
      |
      v
Chatbot API
      |
      v
Understand User Intent
      |
      +--------------------------+
      |                          |
      v                          v
Structured Search           Semantic Search
      |                          |
      +------------+-------------+
                   |
                   v
         Relevant Product Data
                   |
                   v
            AI Response
                   |
                   v
             User Response
```

The final future integration will be:

```text
Customer
   |
   v
WhatsApp
   |
   v
Zoho SalesIQ
   |
   v
Chatbot Backend
   |
   v
Product Excel Data
   |
   v
AI Response
   |
   v
Zoho SalesIQ
   |
   v
Customer
```

For now, build and test the backend independently.

---

# Step 1: Analyze the Existing Excel File

First, inspect the project directory.

Find all files with extensions:

```text
.xlsx
.xls
.csv
```

For the product data file:

- List all sheet names.
- Identify row count.
- Identify all columns.
- Show a small sample of the data.
- Detect missing values.
- Detect duplicate rows.
- Identify possible product-related columns.

Try to identify fields such as:

- Product ID
- Product Name
- Category
- Sub-category
- Brand
- Price
- Description
- Usage
- Size
- Stock
- Product URL

However, use the actual fields available in the Excel file.

After analyzing the data, create a clear mapping between the Excel columns and the chatbot product model.

---

# Step 2: Build a Flexible Product Data Loader

Create a service responsible for loading product data.

The service should:

1. Read the Excel file.
2. Support multiple sheets if necessary.
3. Clean column names.
4. Handle missing values.
5. Remove unnecessary duplicate records.
6. Preserve the original product information.
7. Create a normalized internal product format.

Do not modify the original Excel file.

The application should be able to reload the Excel data without requiring major code changes.

---

# Step 3: Create Product Search

Implement two types of product search.

## A. Structured Search

Use exact filtering when the user asks for:

- Product name
- Category
- Price range
- Brand
- Other structured fields

Examples:

```text
Show products under ₹500.
```

```text
Show bathroom cleaning products.
```

```text
What is the price of Product X?
```

The system should search the Excel data directly.

---

## B. Semantic Search

Use semantic search when the user describes their requirement.

Example:

```text
I need something to remove grease from a kitchen surface.
```

The user may not know the product name.

The system should search product descriptions and other relevant fields to find suitable products.

Use a vector database such as ChromaDB or FAISS.

---

# Step 4: Build RAG System

Use Retrieval-Augmented Generation.

Workflow:

```text
User Question
      |
      v
Search Relevant Product Information
      |
      v
Retrieve Relevant Products
      |
      v
Send Product Context + User Question to LLM
      |
      v
Generate Final Answer
```

Important rules:

1. Product-specific answers must be based on retrieved Excel data.
2. Never invent product names.
3. Never invent prices.
4. Never invent specifications.
5. Never claim stock availability unless stock data exists.
6. If no relevant product is found, clearly say so.
7. If the user question is unclear, ask a short clarifying question.

Example:

User:

```text
Do you have a product under ₹100 for industrial cleaning?
```

If no matching product exists:

```text
I could not find a matching product under ₹100 in the current product catalog.
```

Do not generate fake product information.

---

# Step 5: Build the FastAPI Backend

Use Python and FastAPI.

Create the following APIs.

## Health Check

```text
GET /health
```

This should confirm that the backend is running.

---

## Chat API

```text
POST /api/chat
```

Request:

```json
{
  "message": "Show me products for floor cleaning",
  "session_id": "test-user-001"
}
```

Response:

```json
{
  "answer": "Here are the available products for floor cleaning.",
  "products": []
}
```

The response should include:

- AI-generated answer
- Relevant product information when available

---

## Product Search API

Create a product search API for debugging and testing.

Example:

```text
GET /api/products/search
```

Support relevant filters based on the actual Excel columns.

---

# Step 6: Design the Project Structure

Use a clean and scalable project structure.

Example:

```text
project/
│
├── app/
│   ├── main.py
│   │
│   ├── api/
│   │   ├── chat.py
│   │   └── products.py
│   │
│   ├── services/
│   │   ├── data_loader.py
│   │   ├── product_search.py
│   │   ├── vector_search.py
│   │   ├── rag_service.py
│   │   └── llm_service.py
│   │
│   ├── models/
│   │   └── schemas.py
│   │
│   └── core/
│       └── config.py
│
├── data/
│   └── product Excel file
│
├── vector_db/
│
├── tests/
│
├── .env.example
├── requirements.txt
├── README.md
└── run.py
```

Adapt this structure if the existing project already has a better structure.

Do not unnecessarily overwrite existing files.

---

# Step 7: LLM Integration

Create the LLM layer so that the provider can be changed easily.

Store API keys in:

```text
.env
```

Do not hardcode API keys.

Create a configuration structure that allows changing:

- LLM provider
- Model
- API key
- Temperature
- Maximum tokens

The chatbot prompt should clearly state:

```text
You are a helpful assistant for cleaning and housekeeping products.

Answer product-related questions using the provided product information.

Rules:

1. Use the provided product data as the source of truth.
2. Do not invent products.
3. Do not invent prices.
4. Do not invent product specifications.
5. If the required information is unavailable, say that clearly.
6. Recommend products only when relevant product information exists.
7. Keep answers concise and suitable for WhatsApp.
```

---

# Step 8: Conversation Examples

The chatbot should support scenarios such as:

### Example 1

User:

```text
What products do you have for floor cleaning?
```

Expected behavior:

- Search relevant category and descriptions.
- Return matching products.
- Provide available product details.

---

### Example 2

User:

```text
Show products under ₹500.
```

Expected behavior:

- Detect price condition.
- Filter products.
- Return matching results.

---

### Example 3

User:

```text
I need something for cleaning glass.
```

Expected behavior:

- Understand the use case.
- Search descriptions and categories.
- Recommend relevant products.

---

### Example 4

User:

```text
What is the price of Product X?
```

Expected behavior:

- Find the product.
- Return the exact available price.

---

### Example 5

User:

```text
Do you have a product for something that is not in the catalog?
```

Expected behavior:

- Do not hallucinate.
- Clearly explain that no matching product was found.

---

# Step 9: Add Logging and Error Handling

Add proper logging.

Log:

- Application startup
- Excel loading
- Number of products loaded
- Search operations
- Errors

Handle errors gracefully.

Examples:

- Excel file not found
- Invalid Excel structure
- Missing required product information
- Vector database failure
- LLM API failure
- No matching product

The API should always return a meaningful response.

---

# Step 10: Testing

Create test cases for:

- Excel loading
- Product search
- Price filtering
- Category filtering
- Semantic search
- Unknown products
- Missing product data

Also create sample API requests for testing.

Use Postman or FastAPI Swagger documentation.

FastAPI documentation should be available at:

```text
/docs
```

---

# Step 11: Prepare for Zoho SalesIQ Integration

Do not implement the full Zoho integration until the chatbot backend is working properly.

However, design the chat API so that it can easily be called by Zoho SalesIQ.

The API should:

1. Receive a customer message.
2. Process the message.
3. Search product data.
4. Generate a response.
5. Return clean JSON.

Future workflow:

```text
Zoho SalesIQ
      |
      v
POST /api/chat
      |
      v
Chatbot Processing
      |
      v
JSON Response
      |
      v
Zoho SalesIQ
```

Keep the integration layer separate from the core chatbot logic.

---

# Development Order

Follow this order strictly:

```text
1. Inspect the existing project folder.
2. Find and analyze the Excel file.
3. Understand the actual Excel columns.
4. Create the product data model.
5. Build the Excel loader.
6. Test the Excel loader.
7. Build structured product search.
8. Test structured search.
9. Build semantic search.
10. Create the vector database.
11. Build RAG.
12. Integrate the LLM.
13. Build the FastAPI chat API.
14. Test the complete chatbot locally.
15. Add logging and error handling.
16. Prepare API documentation.
17. Prepare the backend for Zoho SalesIQ integration.
```

---

# Important Development Rules

- Do not assume the Excel schema.
- Inspect the existing data first.
- Do not modify the original Excel file.
- Do not invent product information.
- Keep business logic separate from API logic.
- Keep LLM logic separate from product search logic.
- Use environment variables for secrets.
- Write clean and maintainable code.
- Add comments only where necessary.
- Do not overengineer the first version.
- Make the MVP work locally before integrating external services.
- Do not integrate WhatsApp directly in the first development phase.
- Zoho SalesIQ integration will be added after the backend chatbot is stable.

---

# Expected Final Result

At the end of the first implementation phase, I should have:

1. A working Python/FastAPI project.
2. The existing Excel product file automatically loaded.
3. Product data analyzed and searchable.
4. Structured search working.
5. Semantic search working.
6. RAG implemented.
7. An LLM-powered chatbot.
8. A `/api/chat` endpoint.
9. API documentation through FastAPI `/docs`.
10. Proper error handling.
11. Code ready for future Zoho SalesIQ integration.

Start by inspecting the existing project folder and Excel file.

Before making assumptions about the product data, analyze the Excel structure first and explain what columns and data are available.

Then implement the project step by step.