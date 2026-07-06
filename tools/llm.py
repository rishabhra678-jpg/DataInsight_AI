"""Google Gemini API interaction wrapper for DataInsightAI."""

import os
import logging
from typing import Type, TypeVar, Optional
from pydantic import BaseModel
from dotenv import load_dotenv

# Import Google GenAI SDK
try:
    from google import genai
    from google.genai import types
    from google.genai.errors import APIError
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False

load_dotenv()
logger = logging.getLogger("DataInsightAI.LLM")

T = TypeVar("T", bound=BaseModel)

class LLMClient:
    """Wrapper class for Google Gemini API Client operations."""

    def __init__(self, api_key: Optional[str] = None, default_model: Optional[str] = None):
        """Initialize LLM Client using environment or provided keys."""
        if not GENAI_AVAILABLE:
            raise ImportError(
                "The 'google-genai' package is not installed. Please install it using pip install google-genai."
            )

        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            logger.warning("GEMINI_API_KEY environment variable is not set. API calls will fail.")

        self.default_model = default_model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        
        try:
            # Initialize the Client. If api_key is None, it defaults to GEMINI_API_KEY env var automatically.
            self.client = genai.Client(api_key=self.api_key) if self.api_key else genai.Client()
        except Exception as e:
            logger.error(f"Failed to initialize Gemini Client: {e}")
            self.client = None

    def generate_text(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.1,
    ) -> str:
        """Generate a plain text response from Gemini.

        Args:
            prompt: User message prompt.
            system_instruction: Optional developer system instruction.
            model: Optional model override.
            temperature: Sampling temperature (0.0 to 2.0).

        Returns:
            The text response from the model or an empty string on failure.
        """
        if not self.client:
            logger.error("Gemini client is not initialized.")
            return "Error: LLM Client not initialized. Please verify your GEMINI_API_KEY."

        target_model = model or self.default_model
        
        # Configure request options
        config = types.GenerateContentConfig(
            temperature=temperature,
            system_instruction=system_instruction,
        )

        try:
            logger.debug(f"Calling Gemini ({target_model}) for text generation...")
            response = self.client.models.generate_content(
                model=target_model,
                contents=prompt,
                config=config,
            )
            return response.text or ""
        except APIError as ae:
            logger.error(f"Gemini API Error occurred: {ae}")
            return f"API Error: {ae.message}"
        except Exception as e:
            logger.error(f"Unexpected error during text generation: {e}")
            return f"Unexpected Error: {str(e)}"

    def generate_structured(
        self,
        prompt: str,
        response_schema: Type[T],
        system_instruction: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.1,
    ) -> Optional[T]:
        """Generate structured JSON output validated against a Pydantic schema.

        Args:
            prompt: User message prompt.
            response_schema: Pydantic model class to validate output schema.
            system_instruction: Optional developer system instruction.
            model: Optional model override.
            temperature: Sampling temperature.

        Returns:
            An instance of the response_schema Pydantic model, or None on failure.
        """
        if not self.client:
            logger.error("Gemini client is not initialized.")
            return None

        target_model = model or self.default_model

        # Configure request with schema requirements
        config = types.GenerateContentConfig(
            temperature=temperature,
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=response_schema,
        )

        try:
            logger.debug(f"Calling Gemini ({target_model}) for structured generation...")
            response = self.client.models.generate_content(
                model=target_model,
                contents=prompt,
                config=config,
            )
            
            # Since response_mime_type is application/json and response_schema is provided,
            # we can validate response.text
            response_text = response.text
            if not response_text:
                logger.error("Received empty response from Gemini.")
                return None
                
            return response_schema.model_validate_json(response_text)
            
        except APIError as ae:
            logger.error(f"Gemini API Error during structured generation: {ae}")
            return None
        except Exception as e:
            logger.error(f"Failed to generate or parse structured output: {e}")
            return None
