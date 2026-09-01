"""
Pydantic schemas for request/response models.
These are based on the actual columns found in the CSV product data file.
"""

from typing import Optional, List
from datetime import datetime
from pydantic import BaseModel, Field



# ──────────────────────────────────────────────
# Internal Product Model (matches CSV columns)
# ──────────────────────────────────────────────
class Product(BaseModel):
    product_id: str
    product_name: str
    category: str
    company: str
    usage_unit: str
    hsn_code: str
    gst_rate: float
    sales_rate: float
    corporate_price: float
    reseller_price: float
    mrp: float
    availability: str
    description: str

    @property
    def discounted_price(self) -> float:
        """Effective price (mapping for backward compatibility where needed)."""
        return self.sales_rate if self.sales_rate else self.corporate_price

    def _fmt_price(self, value: float, label: str) -> str:
        """Format a price field: show actual value or 'Not Available' if zero."""
        if value and value > 0:
            return f"{label}: ₹{value:.2f}"
        return f"{label}: Not Available"

    def to_context_string(self) -> str:
        """Flat text representation passed to the LLM as product context.
        
        Prices that are 0 or missing are shown as 'Not Available' so the LLM
        does not display misleading ₹0.00 values to customers.
        """
        return (
            f"Product: {self.product_name}\n"
            f"Category: {self.category}\n"
            f"Company: {self.company}\n"
            f"{self._fmt_price(self.sales_rate, 'Sales Rate')}\n"
            f"{self._fmt_price(self.mrp, 'MRP')}\n"
            f"{self._fmt_price(self.corporate_price, 'Corporate Price')}\n"
            f"{self._fmt_price(self.reseller_price, 'Reseller Price')}\n"
            f"Unit: {self.usage_unit}\n"
            f"Availability: {self.availability}\n"
            f"Description: {self.description}"
        )


# ──────────────────────────────────────────────
# API Request Models
# ──────────────────────────────────────────────
class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000, description="Customer message")
    session_id: str = Field(default="anonymous", description="Session identifier for conversation tracking")


class ProductSearchRequest(BaseModel):
    query: Optional[str] = Field(None, description="Free-text search query")
    category: Optional[str] = Field(None, description="Filter by product category")
    brand: Optional[str] = Field(None, description="Filter by brand/company")
    min_price: Optional[float] = Field(None, ge=0, description="Minimum price in INR")
    max_price: Optional[float] = Field(None, ge=0, description="Maximum price in INR")
    availability: Optional[str] = Field(None, description="Filter by availability status")
    limit: int = Field(default=10, ge=1, le=50, description="Maximum number of results")


# ──────────────────────────────────────────────
# API Response Models
# ──────────────────────────────────────────────
class ProductSummary(BaseModel):
    """Lightweight product representation returned in API responses."""
    product_id: str
    product_name: str
    category: str
    company: str
    sales_rate: float
    corporate_price: float
    reseller_price: float
    mrp: float
    usage_unit: str
    availability: str
    description: str

    @classmethod
    def from_product(cls, product: "Product") -> "ProductSummary":
        """Convert a full Product model to a lightweight ProductSummary."""
        return cls(
            product_id=product.product_id,
            product_name=product.product_name,
            category=product.category,
            company=product.company,
            sales_rate=product.sales_rate,
            corporate_price=product.corporate_price,
            reseller_price=product.reseller_price,
            mrp=product.mrp,
            usage_unit=product.usage_unit,
            availability=product.availability,
            description=product.description,
        )


class ChatResponse(BaseModel):
    answer: str = Field(..., description="AI-generated answer")
    products: List[ProductSummary] = Field(default_factory=list, description="Relevant products found")
    session_id: str
    search_method: str = Field(default="none", description="Which search was used: structured, semantic, or hybrid")


class ProductSearchResponse(BaseModel):
    results: List[ProductSummary]
    total_found: int
    query_info: dict


class HealthResponse(BaseModel):
    status: str
    version: str
    products_loaded: int
    vector_db_ready: bool
    csv_file: str


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None


# ──────────────────────────────────────────────
# Conversation History Models
# ──────────────────────────────────────────────
class MessageRecord(BaseModel):
    """Single message turn returned by the history endpoint."""
    role: str
    content: str
    created_at: datetime


class HistoryResponse(BaseModel):
    """Full conversation history for a session."""
    session_id: str
    messages: List[MessageRecord]
    total_messages: int

