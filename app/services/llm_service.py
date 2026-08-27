"""
LLM Service — OpenAI Integration.

Responsibilities:
- Manage the OpenAI client (key loaded from .env, never hardcoded).
- Send a system prompt + product context + user message to the LLM.
- Return a clean text response.
- Handle API errors gracefully.

API Key Safety:
- Key is read exclusively from the OPENAI_API_KEY environment variable.
- The key is never logged or included in any response.
- Each call is optimised to use the minimum tokens necessary.
"""

import logging
from typing import List

from openai import OpenAI, OpenAIError

from app.core.config import (
    OPENAI_API_KEY,
    LLM_MODEL,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
    SYSTEM_PROMPT,
)
from app.models.schemas import Product

logger = logging.getLogger(__name__)


class LLMService:
    """
    Wraps the OpenAI API to generate chatbot responses.
    Provider can be swapped by changing config.py settings.
    """

    def __init__(self):
        if not OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY is not set. "
                "Please add it to your .env file."
            )
        self._client = OpenAI(api_key=OPENAI_API_KEY)
        logger.info(f"LLM Service initialised | provider=openai model={LLM_MODEL}")

    def generate_response(
        self,
        user_message: str,
        products: List[Product],
        conversation_history: List[dict] = None,
        max_products: int = 5,
    ) -> str:
        """
        Generate an AI response using the provided product context.

        Args:
            user_message:          The original customer question.
            products:              Retrieved product data to include in context.
            conversation_history:  Previous turns as [{"role": ..., "content": ...}].
                                   Injected between system prompt and current message.
            max_products:          Limit how many products are sent to the LLM (controls token cost).

        Returns:
            AI-generated answer string.
        """
        context_products = products[:max_products]

        if context_products:
            product_context = "\n\n---\n\n".join(
                [p.to_context_string() for p in context_products]
            )
            context_block = (
                f"PRODUCT INFORMATION FROM CATALOG:\n\n"
                f"{product_context}\n\n"
                f"[{len(context_products)} product(s) shown above]"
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

llm_service = LLMService()

