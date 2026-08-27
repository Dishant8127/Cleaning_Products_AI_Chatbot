"""
Excel Data Loader Service.

Responsibilities:
- Read cleaning_product.xlsx without modifying it.
- Clean and normalise column names.
- Handle missing/duplicate rows.
- Convert raw rows into Product model instances.
- Provide a reload() method so data can be refreshed without restarting.
"""

import logging
import pandas as pd
from pathlib import Path
from typing import List, Optional, Dict, Any

from app.core.config import EXCEL_FILE
from app.models.schemas import Product

logger = logging.getLogger(__name__)


def _clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise column names: lowercase, strip whitespace, replace spaces with underscores."""
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    return df


def _parse_product_row(row: Dict[str, Any]) -> Optional[Product]:
    """Convert a DataFrame row dict into a Product model. Returns None on parse failure."""
    try:
        return Product(
            product_id=str(row.get("product_id", "")).strip(),
            product_name=str(row.get("product_name", "")).strip(),
            category=str(row.get("category", "")).strip(),
            subcategory=str(row.get("subcategory", "")).strip(),
            brand=str(row.get("brand", "")).strip(),
            price_inr=float(row.get("price_inr", 0.0)),
            discount_percent=float(row.get("discount_percent", 0.0)),
            size_variant=str(row.get("size_variant", "")).strip(),
            unit_type=str(row.get("unit_type", "")).strip(),
            description=str(row.get("description", "")).strip(),
            usage_instructions=str(row.get("usage_instructions", "")).strip(),
            availability=str(row.get("availability", "")).strip(),
            rating=float(row.get("rating", 0.0)),
            sku=str(row.get("sku", "")).strip(),
        )
    except Exception as e:
        logger.warning(f"Skipping row due to parse error: {e} | Row: {row}")
        return None


class DataLoader:
    """
    Singleton-style service that loads and caches product data from Excel.
    Call reload() to refresh data from disk without restarting the server.
    """

    def __init__(self, excel_path: Path = EXCEL_FILE):
        self._excel_path = excel_path
        self._products: List[Product] = []
        self._categories: List[str] = []
        self._subcategories: List[str] = []
        self._brands: List[str] = []
        self._loaded: bool = False

    # ──────────────────────────────────────────
    # Public Interface
    # ──────────────────────────────────────────

    def load(self) -> None:
        """Load product data from Excel. Raises if file not found or invalid."""
        if not self._excel_path.exists():
            raise FileNotFoundError(
                f"Excel file not found at: {self._excel_path}. "
                "Please ensure cleaning_product.xlsx is in the data/ folder."
            )

        logger.info(f"Loading product data from: {self._excel_path}")

        try:
            xl = pd.ExcelFile(self._excel_path)
            all_products: List[Product] = []

            for sheet_name in xl.sheet_names:
                df = xl.parse(sheet_name)
                df = _clean_column_names(df)

                # Drop fully empty rows
                df.dropna(how="all", inplace=True)

                # Drop exact duplicate rows
                before = len(df)
                df.drop_duplicates(inplace=True)
                after = len(df)
                if before != after:
                    logger.warning(f"Sheet '{sheet_name}': removed {before - after} duplicate rows.")

                # Parse each row
                for row_dict in df.to_dict(orient="records"):
                    product = _parse_product_row(row_dict)
                    if product:
                        all_products.append(product)

                logger.info(f"Sheet '{sheet_name}': loaded {len(all_products)} products so far.")

            self._products = all_products
            self._refresh_lookups()
            self._loaded = True

            logger.info(
                f"Data load complete. "
                f"Total products: {len(self._products)}, "
                f"Categories: {len(self._categories)}, "
                f"Brands: {len(self._brands)}"
            )

        except Exception as e:
            logger.error(f"Failed to load Excel file: {e}")
            raise

    def reload(self) -> None:
        """Re-read the Excel file and refresh the in-memory product list."""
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
    def subcategories(self) -> List[str]:
        self._ensure_loaded()
        return self._subcategories

    @property
    def brands(self) -> List[str]:
        self._ensure_loaded()
        return self._brands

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
        """Pre-build sorted unique lists for categories, subcategories, brands."""
        self._categories = sorted({p.category for p in self._products})
        self._subcategories = sorted({p.subcategory for p in self._products})
        self._brands = sorted({p.brand for p in self._products})

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()


# Module-level singleton used across the application
data_loader = DataLoader()
