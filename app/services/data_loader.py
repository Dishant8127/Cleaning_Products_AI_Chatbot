"""
CSV Data Loader Service.

Responsibilities:
- Read JKD Items Rate List_sample_items.csv without modifying it.
- Filter out deactivated items.
- Convert raw rows into Product model instances.
- Provide a reload() method so data can be refreshed without restarting.
"""

import logging
import pandas as pd
from pathlib import Path
from typing import List, Optional, Dict, Any

from app.core.config import CSV_FILE
from app.models.schemas import Product

logger = logging.getLogger(__name__)


def _clean_price(val: Any) -> float:
    """Helper to convert string prices with commas into floats."""
    if pd.isna(val) or val == '-':
        return 0.0
    try:
        return float(str(val).replace(',', '').strip())
    except Exception:
        return 0.0


def _parse_product_row(row: Dict[str, Any], index: int) -> Optional[Product]:
    """Convert a DataFrame row dict into a Product model. Returns None on parse failure."""
    try:
        # Generate a product ID if Sr No is missing
        sr_no = row.get("Sr No")
        product_id = str(int(sr_no)) if pd.notna(sr_no) else f"item_{index}"
        
        item_name = str(row.get("Item Name", "")).strip()
        hsn_code = str(row.get("HSN/SAC", "")).strip()
        category = str(row.get("Category", "")).strip()
        company = str(row.get("Company", "")).strip()
        if company == "nan":
            company = "Unknown"
            
        usage_unit = str(row.get("Usage unit", "")).strip()
        gst_rate = float(row.get("Intra State Tax Rate", 0.0))
        
        sales_rate = _clean_price(row.get("Sales Rate"))
        corporate_price = _clean_price(row.get("Corporate Price"))
        reseller_price = _clean_price(row.get("Reseller Price"))
        mrp = _clean_price(row.get("MRP"))

        # In this dataset, Active items are considered In Stock
        availability = "In Stock"

        return Product(
            product_id=product_id,
            product_name=item_name,
            category=category,
            company=company,
            usage_unit=usage_unit,
            hsn_code=hsn_code,
            gst_rate=gst_rate,
            sales_rate=sales_rate,
            corporate_price=corporate_price,
            reseller_price=reseller_price,
            mrp=mrp,
            availability=availability,
            description=item_name,  # Using item name as description
        )
    except Exception as e:
        logger.warning(f"Skipping row due to parse error: {e} | Row: {row.get('Item Name')}")
        return None


class DataLoader:
    """
    Singleton-style service that loads and caches product data from CSV.
    Call reload() to refresh data from disk without restarting the server.
    """

    def __init__(self, csv_path: Path = CSV_FILE):
        self._csv_path = csv_path
        self._products: List[Product] = []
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
            all_products: List[Product] = []
            
            # Filter to active items only
            if 'Unnamed: 7' in df.columns:
                df = df[df['Unnamed: 7'] == 'Active']
            else:
                logger.warning("'Unnamed: 7' status column not found. Loading all rows.")

            # Drop fully empty rows
            df.dropna(how="all", inplace=True)

            # Drop exact duplicate rows
            before = len(df)
            df.drop_duplicates(inplace=True)
            after = len(df)
            if before != after:
                logger.warning(f"Removed {before - after} duplicate rows.")

            # Parse each row
            for index, row_dict in enumerate(df.to_dict(orient="records")):
                product = _parse_product_row(row_dict, index)
                if product:
                    all_products.append(product)

            self._products = all_products
            self._refresh_lookups()
            self._loaded = True

            logger.info(
                f"Data load complete. "
                f"Total products: {len(self._products)}, "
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
    def products(self) -> List[Product]:
        self._ensure_loaded()
        return self._products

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
        return len(self._products)

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    # ──────────────────────────────────────────
    # Internal Helpers
    # ──────────────────────────────────────────

    def _refresh_lookups(self) -> None:
        """Pre-build sorted unique lists for categories and companies."""
        self._categories = sorted({p.category for p in self._products if p.category})
        self._companies = sorted({p.company for p in self._products if p.company})

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()


# Module-level singleton used across the application
data_loader = DataLoader()
