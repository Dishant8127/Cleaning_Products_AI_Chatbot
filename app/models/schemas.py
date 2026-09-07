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
    status: str = "unknown"  # "active", "deactivate", or "unknown"
    raw_status: Optional[str] = ""
    status_column: Optional[str] = ""
    row_index: Optional[int] = None
    sales_rate: float
    corporate_price: float
    reseller_price: float
    mrp: float
    distributor_price: float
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

    def to_context_string(self, customer_type: Optional[str] = None, show_mrp: bool = False) -> str:
        """Flat text representation passed to the LLM as product context.

        Args:
            customer_type: One of "enterprise", "reseller", "distributor", or None.
                           When provided, only the matching price column is shown so
                           the LLM cannot accidentally reveal other price tiers.
                           When None (unknown type), all three price fields are shown
                           along with a note that clarification is needed.
            show_mrp:     Only include MRP when explicitly requested by the customer.
                           Default is False to avoid showing MRP unprompted.

        Prices that are 0 or missing are shown as 'Not Available' so the LLM
        does not display misleading ₹0.00 values to customers.
        """
        if customer_type == "enterprise":
            price_line = self._fmt_price(self.corporate_price, "Your Price (Corporate)")
        elif customer_type == "reseller":
            price_line = self._fmt_price(self.reseller_price, "Your Price (Reseller)")
        elif customer_type == "distributor":
            price_line = self._fmt_price(self.distributor_price, "Your Price (Distributor)")
        else:
            # Unknown type: show all three so LLM can prompt for clarification
            price_line = (
                f"{self._fmt_price(self.corporate_price, 'Corporate Price')}\n"
                f"{self._fmt_price(self.reseller_price, 'Reseller Price')}\n"
                f"{self._fmt_price(self.distributor_price, 'Distributor Price')}"
            )

        if self.status == "active":
            availability_line = "Availability: Currently Available"
        elif self.status == "unknown":
            availability_line = "Availability: Needs confirmation by our team"
        else:
            availability_line = "Availability: Team will inform customer shortly"

        lines = [
            f"Product: {self.product_name}",
            f"Category: {self.category}",
            f"Company: {self.company}",
            f"{self._fmt_price(self.sales_rate, 'Sales Rate')}",
            f"{price_line}",
        ]

        # Only include MRP when explicitly requested
        if show_mrp and self.mrp > 0:
            lines.append(f"MRP: ₹{self.mrp:.2f}")

        lines.extend([
            f"{availability_line}",
            f"Unit: {self.usage_unit}",
            f"Description: {self.description}",
        ])

        return "\n".join(lines)


# ──────────────────────────────────────────────
# API Request Models
# ──────────────────────────────────────────────
class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000, description="Customer message")
    session_id: str = Field(default="anonymous", description="Session identifier for conversation tracking")


class ProductSearchRequest(BaseModel):
    query: Optional[str] = Field(None, description="Free-text search query")
    category: Optional[str] = Field(None, description="Filter by product category")
    company: Optional[str] = Field(None, description="Filter by company")
    min_price: Optional[float] = Field(None, ge=0, description="Minimum price in INR")
    max_price: Optional[float] = Field(None, ge=0, description="Maximum price in INR")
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
    status: str
    sales_rate: float
    corporate_price: float
    reseller_price: float
    mrp: float
    distributor_price: float
    usage_unit: str
    description: str

    @classmethod
    def from_product(cls, product: "Product") -> "ProductSummary":
        """Convert a full Product model to a lightweight ProductSummary."""
        return cls(
            product_id=product.product_id,
            product_name=product.product_name,
            category=product.category,
            company=product.company,
            status=product.status,
            sales_rate=product.sales_rate,
            corporate_price=product.corporate_price,
            reseller_price=product.reseller_price,
            mrp=product.mrp,
            distributor_price=product.distributor_price,
            usage_unit=product.usage_unit,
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
