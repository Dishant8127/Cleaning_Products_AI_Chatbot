"""
Pydantic schemas for request/response models.
These are based on the actual columns found in cleaning_product.xlsx.
"""

from typing import Optional, List
from datetime import datetime
from pydantic import BaseModel, Field



# ──────────────────────────────────────────────
# Internal Product Model (matches Excel columns)
# ──────────────────────────────────────────────
class Product(BaseModel):
    product_id: str
    product_name: str
    category: str
    subcategory: str
    brand: str
    price_inr: float
    discount_percent: float
    size_variant: str
    unit_type: str
    description: str
    usage_instructions: str
    availability: str 
    rating: float
    sku: str

    @property
    def discounted_price(self) -> float:
        """Effective price after applying discount."""
        return round(self.price_inr * (1 - self.discount_percent / 100), 2)

    def to_context_string(self) -> str:
        """Flat text representation passed to the LLM as product context."""
        discount_info = (
            f" (Discount: {int(self.discount_percent)}% OFF — ₹{self.discounted_price:.2f} effective)"
            if self.discount_percent > 0
            else ""
        )
        return (
            f"Product: {self.product_name}\n"
            f"Category: {self.category} > {self.subcategory}\n"
            f"Brand: {self.brand}\n"
            f"Price: ₹{self.price_inr:.2f}{discount_info}\n"
            f"Size: {self.size_variant} ({self.unit_type})\n"
            f"Availability: {self.availability}\n"
            f"Rating: {self.rating}/5\n"
            f"SKU: {self.sku}\n"
            f"Description: {self.description}\n"
            f"Usage: {self.usage_instructions}"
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
    subcategory: Optional[str] = Field(None, description="Filter by product subcategory")
    brand: Optional[str] = Field(None, description="Filter by brand")
    min_price: Optional[float] = Field(None, ge=0, description="Minimum price in INR")
    max_price: Optional[float] = Field(None, ge=0, description="Maximum price in INR")
    availability: Optional[str] = Field(None, description="Filter by availability status")
    min_rating: Optional[float] = Field(None, ge=0, le=5, description="Minimum product rating")
    limit: int = Field(default=10, ge=1, le=50, description="Maximum number of results")


# ──────────────────────────────────────────────
# API Response Models
# ──────────────────────────────────────────────
class ProductSummary(BaseModel):
    """Lightweight product representation returned in API responses."""
    product_id: str
    product_name: str
    category: str
    subcategory: str
    brand: str
    price_inr: float
    discount_percent: float
    discounted_price: float
    size_variant: str
    unit_type: str
    availability: str
    rating: float
    sku: str
    description: str

    @classmethod
    def from_product(cls, product: "Product") -> "ProductSummary":
        """Convert a full Product model to a lightweight ProductSummary."""
        return cls(
            product_id=product.product_id,
            product_name=product.product_name,
            category=product.category,
            subcategory=product.subcategory,
            brand=product.brand,
            price_inr=product.price_inr,
            discount_percent=product.discount_percent,
            discounted_price=product.discounted_price,
            size_variant=product.size_variant,
            unit_type=product.unit_type,
            availability=product.availability,
            rating=product.rating,
            sku=product.sku,
            description=product.description,
        )


class ChatResponse(BaseModel):
    answer: str = Field(..., description="AI-generated answer")
    # products: List[ProductSummary] = Field(default_factory=list, description="Relevant products found")
    session_id: str
    # search_method: str = Field(default="none", description="Which search was used: structured, semantic, or hybrid")


class ProductSearchResponse(BaseModel):
    results: List[ProductSummary]
    total_found: int
    query_info: dict


class HealthResponse(BaseModel):
    status: str
    version: str
    products_loaded: int
    vector_db_ready: bool
    excel_file: str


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

