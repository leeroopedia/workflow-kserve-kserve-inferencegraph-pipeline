"""
Pipeline validation for InferenceGraph deployments.

Validates that deployed InferenceServices are ready and that the
InferenceGraph is correctly routing requests.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Optional

import requests

logger = logging.getLogger(__name__)


class PipelineValidator:
    """Validates an InferenceGraph pipeline by sending test requests.

    Attributes:
        graph_url: The URL of the deployed InferenceGraph endpoint.
        timeout: Request timeout in seconds.
    """

    def __init__(
        self,
        graph_url: str,
        timeout: int = 30,
        headers: Optional[dict[str, str]] = None,
    ) -> None:
        self.graph_url = graph_url.rstrip("/")
        self.timeout = timeout
        self.headers = headers or {"Content-Type": "application/json"}

    def send_request(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Send a prediction request to the InferenceGraph.

        Args:
            input_data: The input payload (e.g., ``{"instances": [[6.8, 2.8, 4.8, 1.4]]}``).

        Returns:
            The response from the graph as a dictionary.

        Raises:
            requests.HTTPError: If the request fails.
        """
        logger.info("Sending request to %s", self.graph_url)
        response = requests.post(
            self.graph_url,
            json=input_data,
            headers=self.headers,
            timeout=self.timeout,
        )
        response.raise_for_status()
        result = response.json()
        logger.info("Received response: %s", json.dumps(result, indent=2))
        return result

    def validate_sequence(
        self,
        input_data: dict[str, Any],
        expected_key: str = "predictions",
    ) -> bool:
        """Validate a Sequence graph returns predictions from the last step.

        Args:
            input_data: Test input payload.
            expected_key: Expected key in the response (default: ``predictions``).

        Returns:
            True if validation passes.
        """
        result = self.send_request(input_data)
        if expected_key not in result:
            logger.error(
                "Sequence validation failed: expected key '%s' in response, got keys: %s",
                expected_key,
                list(result.keys()),
            )
            return False
        logger.info("Sequence validation passed.")
        return True

    def validate_ensemble(
        self,
        input_data: dict[str, Any],
        expected_models: list[str],
    ) -> bool:
        """Validate an Ensemble graph returns keyed results from all models.

        Args:
            input_data: Test input payload.
            expected_models: List of model names expected in the response keys.

        Returns:
            True if validation passes.
        """
        result = self.send_request(input_data)
        missing = [m for m in expected_models if m not in result]
        if missing:
            logger.error(
                "Ensemble validation failed: missing models in response: %s",
                missing,
            )
            return False
        logger.info("Ensemble validation passed. Models in response: %s", list(result.keys()))
        return True

    def validate_splitter(
        self,
        input_data: dict[str, Any],
        num_requests: int = 20,
    ) -> dict[str, int]:
        """Validate a Splitter graph by sending multiple requests and observing distribution.

        Args:
            input_data: Test input payload.
            num_requests: Number of requests to send for traffic distribution analysis.

        Returns:
            Dictionary mapping response signatures to request counts.
        """
        distribution: dict[str, int] = {}
        for i in range(num_requests):
            result = self.send_request(input_data)
            signature = json.dumps(result, sort_keys=True)
            distribution[signature] = distribution.get(signature, 0) + 1

        logger.info(
            "Splitter distribution over %d requests: %d distinct responses",
            num_requests,
            len(distribution),
        )
        return distribution

    def wait_for_ready(
        self,
        max_retries: int = 30,
        retry_interval: int = 10,
    ) -> bool:
        """Wait for the InferenceGraph endpoint to become ready.

        Args:
            max_retries: Maximum number of retry attempts.
            retry_interval: Seconds between retries.

        Returns:
            True if the endpoint is ready, False if retries exhausted.
        """
        for attempt in range(1, max_retries + 1):
            try:
                response = requests.get(
                    self.graph_url,
                    timeout=self.timeout,
                    headers=self.headers,
                )
                if response.status_code < 500:
                    logger.info("Graph endpoint is ready (attempt %d).", attempt)
                    return True
            except requests.ConnectionError:
                pass
            logger.info(
                "Waiting for graph to be ready (attempt %d/%d)...",
                attempt,
                max_retries,
            )
            time.sleep(retry_interval)

        logger.error("Graph endpoint did not become ready after %d attempts.", max_retries)
        return False
