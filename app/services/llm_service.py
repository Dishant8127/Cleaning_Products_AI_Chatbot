"""
LLM Service — OpenAI Integration.

Responsibilities:
- Manage the OpenAI client pointing to OpenAI API endpoint.
- Send a system prompt + product context + user message to the LLM.
- Return a clean text response.
- Handle API errors gracefully.

API Key Safety:
- Key is read exclusively from the OPENAI_API_KEY environment variable.
- The key is never logged or included in any response.
- Each call is optimised to use the minimum tokens necessary.
"""

import logging
import re
from typing import List, Optional

from openai import OpenAI, OpenAIError

from app.core.config import (
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    LLM_MODEL,
    LLM_PROVIDER,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
    SYSTEM_PROMPT,
)
from app.models.schemas import Product

logger = logging.getLogger(__name__)


# Lines that look like internal reasoning, NOT customer-facing content.
# Matched against individual lines anywhere in the response.
_THINKING_LINE_RE = re.compile(
    r"^(?:"
    r"We need to |We must |Let me |First, |According to |"
    r"The user wants |The user is |Based on the rules |"
    r"I need to |I should |Let's |Okay,? |Alright,? |"
    r"Now we need|We should |So we |Ok so |"
    r"We have to |We can |We will |We would |"
    r"First,? find|First,? get|"
    r"Product \d+: price|"
    r"We need to compare|We need to find|We need to check|"
    r"Now we need to|So now|Then we|After that|"
    r"According to rules|According to the|"
    r"Rule \d+:|Rule 10:|Rule 11:|"
    r"The user asked|The user said|"
    r"Let's format|Let us format|"
    r"Provide up to|Provide the|"
    r"We must not|We should not|"
    r"We can still|We could still|"
    r"However, we|But we |"
    r"\(Other products"
    r")",
    re.IGNORECASE,
)

# A line is "product content" if it contains these markers
_CONTENT_MARKERS = re.compile(
    r"(?:\*\*.*\*\*|₹\d|Price: ₹|MRP:|Sales Rate:|Corporate Price:|Reseller Price:|Distributor Price:)",
    re.IGNORECASE,
)

# Template placeholder lines from the system prompt (e.g. "- Price: [Price]")
_TEMPLATE_LINE_RE = re.compile(
    r"^-\s+(?:Price|Discount|MRP|Sales Rate|Corporate Price|Reseller Price|Distributor Price):\s*\[.*\]\s*$",
    re.IGNORECASE,
)

# Thinking lines that reference template/format instructions
_TEMPLATE_THINKING_RE = re.compile(
    r"(?:Should we show|Not specified but|Better to show|We can show|"
    r"The instructions|instructions:|format as|formatted as|"
    r"Keep format|keep the format|to keep format)",
    re.IGNORECASE,
)


def _strip_thinking_leak(text: str) -> str:
    """
    Detect and strip LLM internal reasoning that leaked into the response.

    Handles:
    1. Thinking at the START — skip to first content line.
    2. Thinking in the MIDDLE — remove thinking lines between content blocks.
    3. Template placeholder lines from system prompt.
    4. Thinking about template formatting.
    """
    if not text or not text.strip():
        return text

    lines = text.strip().split("\n")
    cleaned_lines = []
    removed_count = 0

    for line in lines:
        stripped = line.strip()

        # Empty lines: keep (preserve formatting between paragraphs)
        if not stripped:
            cleaned_lines.append(line)
            continue

        # Skip template placeholder lines (e.g. "- Price: [Price]")
        if _TEMPLATE_LINE_RE.match(stripped):
            removed_count += 1
            continue

        # Skip thinking lines about template formatting
        if _TEMPLATE_THINKING_RE.search(stripped):
            removed_count += 1
            continue

        # Check if this line looks like thinking
        is_thinking = bool(_THINKING_LINE_RE.match(stripped))

        # If line starts with thinking BUT contains real product data (₹ with actual number, not template),
        # it's a borderline product listing — keep it.
        has_real_price = bool(re.search(r'₹\d[\d,.]+', stripped))  # ₹ followed by digits
        if is_thinking and has_real_price:
            is_thinking = False

        if is_thinking:
            removed_count += 1
            logger.debug(f"Removed thinking line: {stripped[:80]}")
            continue

        cleaned_lines.append(line)

    result = "\n".join(cleaned_lines).strip()

    # Clean up excessive blank lines left after removal
    result = re.sub(r"\n{3,}", "\n\n", result)

    if removed_count > 0:
        logger.info(f"Stripped {removed_count} thinking line(s) from LLM response.")

    return result if result else text


class LLMService:
    """
    Wraps the OpenAI API to generate chatbot responses.
    Provider can be swapped by changing config.py settings.
    """

    def __init__(self):
        if not OPENAI_API_KEY:
            raise ValueError(
                "LLM API key is not set. "
                "Please add OPENAI_API_KEY to your .env file."
            )
        self._client = OpenAI(
            api_key=OPENAI_API_KEY,
            base_url=OPENAI_BASE_URL,
        )
        logger.info(f"LLM Service initialised | provider={LLM_PROVIDER} model={LLM_MODEL}")

    def generate_response(
        self,
        user_message: str,
        products: List[Product],
        conversation_history: List[dict] = None,
        max_products: int = 5,
        total_count: int = 0,
        customer_type: Optional[str] = None,
        show_mrp: bool = False,
    ) -> str:
        """
        Generate an AI response using the provided product context.

        Args:
            user_message:          The original customer question.
            products:              Retrieved product data to include in context.
            conversation_history:  Previous turns as [{"role": ..., "content": ...}].
                                   Injected between system prompt and current message.
            max_products:          Limit how many products are sent to the LLM (controls token cost).
            total_count:           Total number of matching products before limit applied.
                                   Used to tell the user when results are truncated.
            customer_type:         "enterprise", "reseller", "distributor", or None.
                                   Controls which price tier is shown in the product context.

        Returns:
            AI-generated answer string.
        """
        context_products = products[:max_products]

        if context_products:
            product_context = "\n\n---\n\n".join(
                [p.to_context_string(customer_type=customer_type, show_mrp=show_mrp) for p in context_products]
            )
            # If results were truncated, tell the LLM the total count
            truncation_note = ""
            if total_count > len(context_products):
                truncation_note = f"\n\nNOTE: {total_count} total products match this query. Showing the top {len(context_products)} results."
            context_block = (
                f"PRODUCT INFORMATION FROM CATALOG:\n\n"
                f"{product_context}\n\n"
                f"[{len(context_products)} product(s) shown above]{truncation_note}"
            )
        elif conversation_history:
            context_block = (
                "PRODUCT INFORMATION: No new search results returned. "
                "If this is a follow-up question, use the product details from the previous messages in the conversation."
            )
        else:
            context_block = (
                "PRODUCT INFORMATION: No matching products were found in the catalog "
                "for this query."
            )


        user_prompt = (
            f"{context_block}\n\n"
            f"CUSTOMER QUESTION: {user_message}"
        )

        # Build the messages array:
        # [system prompt] → [conversation history turns] → [current user prompt]
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        if conversation_history:
            # Inject previous turns (already formatted as role/content dicts)
            for turn in conversation_history:
                messages.append({
                    "role": turn["role"],
                    "content": turn["content"],
                })

        messages.append({"role": "user", "content": user_prompt})

        logger.info(
            f"Calling OpenAI | model={LLM_MODEL} products_in_context={len(context_products)} "
            f"history_turns={len(conversation_history) if conversation_history else 0} "
            f"max_tokens={LLM_MAX_TOKENS}"
        )

        try:
            response = self._client.chat.completions.create(
                model=LLM_MODEL,
                temperature=LLM_TEMPERATURE,
                max_tokens=LLM_MAX_TOKENS,
                messages=messages,
            )

            answer = response.choices[0].message.content.strip()
            tokens_used = response.usage.total_tokens if response.usage else "unknown"
            logger.info(f"OpenAI response received | tokens_used={tokens_used}")

            # Safety net: strip leaked thinking if present
            answer = _strip_thinking_leak(answer)

            return answer

        except OpenAIError as e:
            logger.error(f"OpenAI API error: {e}")
            return (
                "I'm sorry, I'm having trouble connecting to the AI service right now. "
                "Please try again in a moment."
            )
        except Exception as e:
            logger.error(f"Unexpected LLM error: {e}")
            return (
                "An unexpected error occurred while generating the response. "
                "Please try again."
            )

class _LazyLLMService:
    """True lazy singleton — LLMService is only created on first attribute access.
    This avoids crashing at import time when OPENAI_API_KEY is not set."""
    _instance = None

    def _get_instance(self):
        if _LazyLLMService._instance is None:
            _LazyLLMService._instance = LLMService()
        return _LazyLLMService._instance

    def __getattr__(self, name):
        return getattr(self._get_instance(), name)


# Lazy singleton: avoids crashing at import time if LLM API key is not set.
# The first actual method call (during RAG pipeline) will initialize it.
llm_service = _LazyLLMService()
