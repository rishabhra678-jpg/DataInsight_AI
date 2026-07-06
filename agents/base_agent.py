"""Base Agent class definition for DataInsightAI."""

import logging

class BaseAgent:
    """Foundational agent class that handles standard logging and naming conventions."""

    def __init__(self) -> None:
        """Initialize base agent with logger class configurations."""
        self.logger = logging.getLogger(f"DataInsightAI.Agent.{self.__class__.__name__}")
        self.logger.info(f"Initializing {self.__class__.__name__}...")
