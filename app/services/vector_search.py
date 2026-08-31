"""
Vector / Semantic Search Service using ChromaDB + local sentence-transformers.

Uses the local 'all-MiniLM-L6-v2' model for embeddings — NO API cost.
Only the final LLM response generation (in rag_service.py) uses NVIDIA NIM.

Workflow:
1. At startup, build a ChromaDB collection by embedding every product's
   searchable text (name + category + subcategory + description + usage).
2. On query, embed the user's question with the same model and retrieve
   the top-K most similar products.
"""

import logging
import os
from pathlib import Path
from typing import List

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from app.core.config import (
    EMBEDDING_MODEL,
    VECTOR_DB_DIR,
    VECTOR_COLLECTION_NAME,
    VECTOR_TOP_K,
)
from app.models.schemas import Product
from app.services.data_loader import data_loader

logger = logging.getLogger(__name__)


# Semantic synonyms for better matching
_SUBCATEGORY_SYNONYMS = {
    'Floor Cleaner': 'floor cleaning, mopping, floor wash, floor care',
    'Bathroom Cleaner': 'bathroom cleaning, toilet wash, restroom cleaning',
    'Glass Cleaner': 'glass cleaning, window cleaning, mirror cleaning, streak free',
    'Toilet Cleaner': 'toilet cleaning, WC cleaning, urinal cleaning, bowl cleaning',
    'Surface Cleaner': 'surface cleaning, countertop, table, multi-surface',
    'Carpet Cleaner': 'carpet cleaning, upholstery, fabric cleaning, rug cleaning',
    'Kitchen Cleaner': 'kitchen cleaning, cooking area, food preparation area',
    'Power Degreaser': 'grease removal, degreasing, oil cleaning, kitchen degreasing, heavy duty degreaser, commercial kitchen grease',
    'Dishwash Liquid': 'dish washing, kitchen cleaning, grease removal, utensil cleaning, dish soap',
    'Disinfectant Cleaner': 'disinfection, sanitization, germ killing, bacteria removal, virus protection',
    'Air Freshener': 'air freshening, odor removal, fragrance, room spray, deodorizer',
    'Hand Wash': 'hand cleaning, hand hygiene, hand soap, hand sanitizer',
    'Laundry Detergent': 'laundry, washing clothes, fabric cleaning, stain removal',
    'Floor Polish': 'floor polishing, floor shining, floor maintenance, floor care',
    'Drain Cleaner': 'drain cleaning, pipe cleaning, unclogging, blockage removal',
    'Waste Bin': 'waste management, garbage, trash disposal, recycling',
}


def _product_to_document(product: Product) -> str:
    """
    Create the text that will be embedded for each product.
    Rich enough to match vague queries, concise enough to keep embeddings focused.
    Includes semantic synonyms for better matching.
    """
    synonyms = _SUBCATEGORY_SYNONYMS.get(product.subcategory, '')
    synonym_text = f". Keywords: {synonyms}" if synonyms else ''
    return (
        f"{product.product_name}. "
        f"Category: {product.category}. "
        f"Subcategory: {product.subcategory}. "
        f"Brand: {product.brand}. "
        f"Description: {product.description}. "
        f"Usage: {product.usage_instructions}{synonym_text}."
    )


class VectorSearchService:
    """
    Manages a ChromaDB persistent collection for semantic product search.
    Uses a local SentenceTransformer for embeddings (no API cost).
    """

    def __init__(self):
        self._client: chromadb.PersistentClient | None = None
        self._collection = None
        self._embedding_model: SentenceTransformer | None = None
        self._ready: bool = False

    def build(self) -> None:
        """
        Build or reuse the ChromaDB collection.
        If the collection already has data, skip re-indexing.
        """
        logger.info("Initialising vector search service...")

        # Ensure vector_db directory exists
        VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)

        # Load local embedding model (downloaded once, then cached)
        logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
        self._embedding_model = SentenceTransformer(EMBEDDING_MODEL)

        # Initialise ChromaDB persistent client
        self._client = chromadb.PersistentClient(
            path=str(VECTOR_DB_DIR),
            settings=Settings(anonymized_telemetry=False),
        )

        # Get or create the collection (cosine similarity)
        self._collection = self._client.get_or_create_collection(
            name=VECTOR_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

        products = data_loader.products

        # Check if re-indexing is needed
        existing_count = self._collection.count()
        if existing_count == len(products):
            logger.info(
                f"Vector collection already indexed with {existing_count} products. Skipping rebuild."
            )
            self._ready = True
            return

        # Clear stale data and rebuild
        if existing_count > 0:
            logger.info(f"Clearing stale collection ({existing_count} entries).")
            self._client.delete_collection(VECTOR_COLLECTION_NAME)
            self._collection = self._client.get_or_create_collection(
                name=VECTOR_COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )

        # Index in batches for memory efficiency
        logger.info(f"Indexing {len(products)} products...")
        BATCH_SIZE = 100
        for i in range(0, len(products), BATCH_SIZE):
            batch = products[i : i + BATCH_SIZE]
            documents = [_product_to_document(p) for p in batch]
            ids = [p.product_id for p in batch]
            embeddings = self._embedding_model.encode(documents, show_progress_bar=False).tolist()

            self._collection.add(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=[{"sku": p.sku, "product_id": p.product_id} for p in batch],
            )
            logger.debug(f"Indexed batch {i // BATCH_SIZE + 1} ({len(batch)} products).")

        logger.info(f"Vector index built. Total indexed: {self._collection.count()} products.")
        self._ready = True

    def search(self, query: str, top_k: int = VECTOR_TOP_K) -> List[Product]:
        """
        Embed the user query and return the top-K most semantically similar products.
        Filters out products that do not meet a minimum relevance threshold.
        """
        if not self._ready:
            logger.warning("Vector search called before index is ready. Returning empty list.")
            return []

        if not query.strip():
            return []

        logger.info(f"Semantic search | query='{query}' top_k={top_k}")

        query_embedding = self._embedding_model.encode([query]).tolist()[0]

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self._collection.count()),
            include=["documents", "metadatas", "distances"]
        )

        # Map returned product IDs back to Product objects
        product_map = {p.product_id: p for p in data_loader.products}
        matched_ids: List[str] = results["ids"][0] if results["ids"] else []
        distances: List[float] = results["distances"][0] if "distances" in results and results["distances"] else []

        products: List[Product] = []
        for i, pid in enumerate(matched_ids):
            distance = distances[i] if i < len(distances) else 1.0
            relevance = 1.0 - distance
            logger.debug(f"Retrieval | id={pid} relevance={relevance:.3f} distance={distance:.3f}")
            
            # Filter low-confidence results (out-of-catalog domains or unrelated cleaning products)
            # Threshold 0.35 allows semantic matches like 'grease' -> 'degreaser'
            # while still filtering unrelated domains (laptops, phones, etc.)
            if relevance >= 0.35:
                if pid in product_map:
                    products.append(product_map[pid])
            else:
                logger.debug(f"Filtered out id={pid} due to low relevance score ({relevance:.3f} < 0.50).")

        logger.info(f"Semantic search returned {len(products)} results meeting threshold.")
        return products

    @property
    def is_ready(self) -> bool:
        return self._ready


# Module-level singleton
vector_search_service = VectorSearchService()
