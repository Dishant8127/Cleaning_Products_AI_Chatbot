"""
CSV Data Loader Service.

Responsibilities:
- Read JKD Items Rate List_sample_items.csv without modifying it.
- Load ALL rows (Active and Deactivated) to allow status-aware lookups.
- Convert raw rows into Product model instances with a `status` field.
- Expose `active_products` (for RAG/vector) and `all_products` (for status checks).
- Provide a reload() method so data can be refreshed without restarting.
"""

import difflib
import logging
import re
import pandas as pd
from pathlib import Path
from typing import List, Optional, Dict, Any

from app.core.config import CSV_FILE
from app.models.schemas import Product

logger = logging.getLogger(__name__)

def normalize_text(value: str) -> str:
    """Normalize whitespace and case for deterministic matching."""
    return " ".join(str(value).strip().lower().split())


def _strip_safe_punctuation(text: str) -> str:
    """Remove punctuation characters while preserving words and numbers."""
    return re.sub(r"[^\w\s]", " ", text)


def normalize_status(raw_value: Any) -> str:
    """Read the status directly from the CSV row ('Active' -> 'active', 'Deactivate' -> 'deactivate')."""
    if pd.isna(raw_value):
        return "unknown"
    val = str(raw_value).strip().lower()
    if val == "active":
        return "active"
    if val == "deactivate":
        return "deactivate"
    return val if val and val != "nan" else "unknown"


def find_status_column(df: pd.DataFrame) -> str:
    """Dynamically locate the product status column in the DataFrame."""
    for col in df.columns:
        if "status" in str(col).lower():
            return col
    return "Unnamed: 7"


def _clean_price(val: Any) -> float:
    """Helper to convert string prices with commas into floats."""
    if pd.isna(val) or val == '-':
        return 0.0
    try:
        return float(str(val).replace(',', '').strip())
    except Exception:
        return 0.0


def _parse_product_row(row: Dict[str, Any], index: int, status_col: str = "Unnamed: 7") -> Optional[Product]:
    """Convert a DataFrame row dict into a Product model. Returns None on parse failure."""
    try:
        sr_no = row.get("Sr No")
        product_id = str(int(sr_no)) if pd.notna(sr_no) else f"item_{index}"

        item_name = str(row.get("Item Name", "")).strip()
        if not item_name or item_name.lower() == "nan":
            return None  # Skip rows with no product name

        hsn_code = str(row.get("HSN/SAC", "")).strip()
        category = str(row.get("Category", "")).strip()
        company = str(row.get("Company", "")).strip()
        if company.lower() == "nan":
            company = "Unknown"

        usage_unit = str(row.get("Usage unit", "")).strip()
        gst_rate = float(row.get("Intra State Tax Rate", 0.0))

        # Read product status and normalize
        raw_status = str(row.get(status_col, "")).strip()
        status = normalize_status(raw_status)

        sales_rate = _clean_price(row.get("Sales Rate"))
        corporate_price = _clean_price(row.get("Corporate Price"))
        reseller_price = _clean_price(row.get("Reseller Price"))
        mrp = _clean_price(row.get("MRP"))
        distributor_price = _clean_price(row.get("Distribu"))

        return Product(
            product_id=product_id,
            product_name=item_name,
            category=category,
            company=company,
            usage_unit=usage_unit,
            hsn_code=hsn_code,
            gst_rate=gst_rate,
            status=status,
            raw_status=raw_status,
            status_column=status_col,
            row_index=index,
            sales_rate=sales_rate,
            corporate_price=corporate_price,
            reseller_price=reseller_price,
            mrp=mrp,
            distributor_price=distributor_price,
            description=item_name,
        )
    except Exception as e:
        logger.warning(f"Skipping row due to parse error: {e} | Row: {row.get('Item Name')}")
        return None


class DataLoader:
    """
    Singleton-style service that loads and caches product data from CSV.

    Exposes two product lists:
      - active_products  (products) : Active products only — used for RAG retrieval and vector indexing.
      - all_products                : All products including Deactivated — used for status-check lookups.

    Call reload() to refresh data from disk without restarting the server.
    """

    def __init__(self, csv_path: Path = CSV_FILE):
        self._csv_path = csv_path
        self._active_products: List[Product] = []   # Active only
        self._all_products: List[Product] = []       # Active + Deactivated
        self._categories: List[str] = []
        self._companies: List[str] = []
        self._loaded: bool = False

    # ──────────────────────────────────────────
    # Public Interface
    # ──────────────────────────────────────────

    def load(self) -> None:
        """Load product data from CSV. Raises if file not found or invalid."""
        if not self._csv_path.exists():
            raise FileNotFoundError(
                f"CSV file not found at: {self._csv_path}. "
                "Please ensure the file is in the data/ folder."
            )

        logger.info(f"Loading product data from: {self._csv_path}")

        try:
            df = pd.read_csv(self._csv_path)

            # Drop fully empty rows
            df.dropna(how="all", inplace=True)

            # Drop exact duplicate rows
            before = len(df)
            df.drop_duplicates(inplace=True)
            after = len(df)
            if before != after:
                logger.warning(f"Removed {before - after} duplicate rows.")

            status_col = find_status_column(df)
            self._status_column = status_col

            # Parse ALL rows (Active + Deactivated) — status is stored on the Product model
            all_parsed: List[Product] = []
            for index, row_dict in enumerate(df.to_dict(orient="records")):
                product = _parse_product_row(row_dict, index, status_col=status_col)
                if product:
                    all_parsed.append(product)

            self._all_products = all_parsed
            self._active_products = [p for p in all_parsed if p.status == "active"]
            self._refresh_lookups()
            self._loaded = True

            deactivated_count = len(self._all_products) - len(self._active_products)
            logger.info(
                f"Data load complete. "
                f"Status column: '{self._status_column}', "
                f"Active products: {len(self._active_products)}, "
                f"Deactivated products: {deactivated_count}, "
                f"Total: {len(self._all_products)}, "
                f"Categories: {len(self._categories)}, "
                f"Companies: {len(self._companies)}"
            )

        except Exception as e:
            logger.error(f"Failed to load CSV file: {e}")
            raise

    def reload(self) -> None:
        """Re-read the CSV file and refresh the in-memory product list."""
        logger.info("Reloading product data...")
        self._loaded = False
        self.load()

    @property
    def status_column(self) -> str:
        """The name of the detected status column in the CSV."""
        self._ensure_loaded()
        return getattr(self, "_status_column", "Unnamed: 7")

    @property
    def products(self) -> List[Product]:
        """Active products only — used for RAG retrieval and vector indexing."""
        self._ensure_loaded()
        return self._active_products

    @property
    def active_products(self) -> List[Product]:
        """Active products only (alias for `products`)."""
        self._ensure_loaded()
        return self._active_products

    @property
    def all_products(self) -> List[Product]:
        """All products including Deactivated — used for status-check lookups."""
        self._ensure_loaded()
        return self._all_products

    @property
    def categories(self) -> List[str]:
        self._ensure_loaded()
        return self._categories

    @property
    def brands(self) -> List[str]:
        # Alias for backward compatibility
        self._ensure_loaded()
        return self._companies

    @property
    def companies(self) -> List[str]:
        self._ensure_loaded()
        return self._companies

    @property
    def total_products(self) -> int:
        """Count of Active products (used for health check)."""
        return len(self._active_products)

    @property
    def total_all_products(self) -> int:
        """Count of all products including Deactivated."""
        return len(self._all_products)

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def get_product_by_name(self, product_name: str) -> Optional[Product]:
        """Lookup a product deterministically across all catalog rows."""
        self._ensure_loaded()
        return get_product_by_name(product_name, self._all_products)

    # ──────────────────────────────────────────
    # Internal Helpers
    # ──────────────────────────────────────────

    def _refresh_lookups(self) -> None:
        """Pre-build sorted unique lists for categories and companies (Active products only)."""
        self._categories = sorted({p.category for p in self._active_products if p.category})
        self._companies = sorted({p.company for p in self._active_products if p.company})

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()


def get_product_by_name(
    product_name: str,
    products_list: Optional[List[Product]] = None,
) -> Optional[Product]:
    """
    Deterministically retrieve a product from the catalog.

    Matching hierarchy:
      1. Exact `Item Name` match.
      2. Normalized exact name match (collapsed whitespace, lowercase).
      3. Safe punctuation-stripped normalized match.
      4. Fuzzy matching only if exact matching fails.

    Returns the complete original Product row (including status, row_index, and pricing).
    """
    if not product_name or not product_name.strip():
        return None

    if products_list is None:
        products_list = data_loader.all_products

    clean_query = product_name.strip()

    # 1. Exact Item Name first
    for p in products_list:
        if p.product_name == clean_query:
            return p

    # 2. Match normalized exact name second
    norm_query = normalize_text(clean_query)
    for p in products_list:
        if normalize_text(p.product_name) == norm_query:
            return p

    # 3. Safe punctuation-stripped normalized match
    stripped_query = normalize_text(_strip_safe_punctuation(clean_query))
    if stripped_query:
        for p in products_list:
            if normalize_text(_strip_safe_punctuation(p.product_name)) == stripped_query:
                return p

    # 4. Fuzzy search only when exact matching fails
    best_match = None
    best_score = 0.0
    for p in products_list:
        norm_p = normalize_text(p.product_name)
        score = difflib.SequenceMatcher(None, norm_query, norm_p).ratio()
        if score > best_score:
            best_score = score
            best_match = p

    if best_match and best_score >= 0.85:
        return best_match

    return None


# Module-level singleton used across the application
data_loader = DataLoader()
