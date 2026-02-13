"""
Kubernetes client helpers for deploying and monitoring InferenceGraph resources.

Provides a thin wrapper around the Kubernetes Python client for common
operations needed when deploying inference pipelines.
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class KubeClient:
    """Simplified Kubernetes client for InferenceGraph operations.

    Uses ``kubectl`` under the hood for portability. For production use,
    consider switching to the ``kubernetes`` Python client.

    Attributes:
        namespace: Default namespace for all operations.
        kubeconfig: Path to kubeconfig file (uses default if None).
    """

    def __init__(
        self,
        namespace: str = "default",
        kubeconfig: Optional[str] = None,
    ) -> None:
        self.namespace = namespace
        self.kubeconfig = kubeconfig

    def _run_kubectl(self, args: list[str], check: bool = True) -> subprocess.CompletedProcess:
        """Execute a kubectl command.

        Args:
            args: Arguments to pass to kubectl.
            check: Whether to raise on non-zero exit code.

        Returns:
            CompletedProcess result.
        """
        cmd = ["kubectl"]
        if self.kubeconfig:
            cmd.extend(["--kubeconfig", self.kubeconfig])
        cmd.extend(["-n", self.namespace])
        cmd.extend(args)

        logger.debug("Running: %s", " ".join(cmd))
        return subprocess.run(cmd, capture_output=True, text=True, check=check)

    def apply_manifest(self, manifest_path: Path) -> bool:
        """Apply a YAML manifest to the cluster.

        Args:
            manifest_path: Path to the YAML manifest file.

        Returns:
            True if the apply succeeded.
        """
        result = self._run_kubectl(["apply", "-f", str(manifest_path)], check=False)
        if result.returncode != 0:
            logger.error("kubectl apply failed: %s", result.stderr)
            return False
        logger.info("Applied manifest: %s", manifest_path)
        for line in result.stdout.strip().split("\n"):
            if line:
                logger.info("  %s", line)
        return True

    def wait_for_inference_service(
        self,
        name: str,
        timeout: int = 300,
        poll_interval: int = 10,
    ) -> bool:
        """Wait for an InferenceService to reach Ready state.

        Args:
            name: Name of the InferenceService.
            timeout: Maximum wait time in seconds.
            poll_interval: Seconds between status checks.

        Returns:
            True if the service became ready within the timeout.
        """
        logger.info("Waiting for InferenceService '%s' to be ready...", name)
        deadline = time.time() + timeout

        while time.time() < deadline:
            result = self._run_kubectl(
                ["get", "inferenceservice", name, "-o", "jsonpath={.status.conditions[?(@.type=='Ready')].status}"],
                check=False,
            )
            if result.stdout.strip() == "True":
                logger.info("InferenceService '%s' is ready.", name)
                return True

            remaining = int(deadline - time.time())
            logger.info(
                "InferenceService '%s' not ready yet (%ds remaining)...",
                name,
                remaining,
            )
            time.sleep(poll_interval)

        logger.error("InferenceService '%s' did not become ready within %ds.", name, timeout)
        return False

    def wait_for_inference_graph(
        self,
        name: str,
        timeout: int = 300,
        poll_interval: int = 10,
    ) -> Optional[str]:
        """Wait for an InferenceGraph to reach Ready state and return its URL.

        Args:
            name: Name of the InferenceGraph.
            timeout: Maximum wait time in seconds.
            poll_interval: Seconds between status checks.

        Returns:
            The graph URL if ready, None if timed out.
        """
        logger.info("Waiting for InferenceGraph '%s' to be ready...", name)
        deadline = time.time() + timeout

        while time.time() < deadline:
            result = self._run_kubectl(
                ["get", "inferencegraph", name, "-o", "jsonpath={.status.url}"],
                check=False,
            )
            url = result.stdout.strip()
            if url:
                logger.info("InferenceGraph '%s' is ready at: %s", name, url)
                return url

            remaining = int(deadline - time.time())
            logger.info(
                "InferenceGraph '%s' not ready yet (%ds remaining)...",
                name,
                remaining,
            )
            time.sleep(poll_interval)

        logger.error("InferenceGraph '%s' did not become ready within %ds.", name, timeout)
        return None

    def get_inference_graph_url(self, name: str) -> Optional[str]:
        """Get the URL of a deployed InferenceGraph.

        Args:
            name: Name of the InferenceGraph.

        Returns:
            The graph URL, or None if not available.
        """
        result = self._run_kubectl(
            ["get", "inferencegraph", name, "-o", "jsonpath={.status.url}"],
            check=False,
        )
        url = result.stdout.strip()
        return url if url else None

    def delete_resource(self, kind: str, name: str) -> bool:
        """Delete a Kubernetes resource.

        Args:
            kind: Resource kind (e.g., ``inferenceservice``, ``inferencegraph``).
            name: Resource name.

        Returns:
            True if deletion succeeded.
        """
        result = self._run_kubectl(["delete", kind, name], check=False)
        if result.returncode != 0:
            logger.error("Failed to delete %s/%s: %s", kind, name, result.stderr)
            return False
        logger.info("Deleted %s/%s", kind, name)
        return True
