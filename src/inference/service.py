"""
InferenceService specification builder.

Generates Kubernetes InferenceService manifests for models that will
participate in an InferenceGraph pipeline.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class InferenceServiceSpec:
    """Specification for a KServe InferenceService resource.

    Attributes:
        name: InferenceService name (must be DNS-compatible).
        framework: Model framework (sklearn, xgboost, tensorflow, pytorch, etc.).
        storage_uri: URI to the model artifacts (gs://, s3://, hf://).
        namespace: Kubernetes namespace. Defaults to ``default``.
        resources: Resource requests/limits for the predictor pod.
        service_account_name: ServiceAccount for storage credentials.
        min_replicas: Minimum number of predictor replicas.
        container_image: Custom container image (overrides framework).
        container_env: Environment variables for custom containers.
    """

    name: str
    framework: Optional[str] = None
    storage_uri: Optional[str] = None
    namespace: str = "default"
    resources: Optional[dict[str, Any]] = None
    service_account_name: Optional[str] = None
    min_replicas: Optional[int] = None
    container_image: Optional[str] = None
    container_env: Optional[dict[str, str]] = None

    def __post_init__(self) -> None:
        if not self.framework and not self.container_image:
            raise ValueError(
                "Either 'framework' or 'container_image' must be specified."
            )

    def to_manifest(self) -> dict:
        """Generate a Kubernetes InferenceService manifest.

        Returns:
            Dictionary representing the YAML manifest.
        """
        manifest: dict[str, Any] = {
            "apiVersion": "serving.kserve.io/v1beta1",
            "kind": "InferenceService",
            "metadata": {
                "name": self.name,
                "namespace": self.namespace,
            },
            "spec": {
                "predictor": self._build_predictor(),
            },
        }
        return manifest

    def _build_predictor(self) -> dict:
        """Build the predictor section of the InferenceService spec."""
        predictor: dict[str, Any] = {}

        if self.min_replicas is not None:
            predictor["minReplicas"] = self.min_replicas

        if self.service_account_name:
            predictor["serviceAccountName"] = self.service_account_name

        if self.container_image:
            container: dict[str, Any] = {
                "image": self.container_image,
                "name": "custom",
            }
            if self.container_env:
                container["env"] = [
                    {"name": k, "value": v}
                    for k, v in self.container_env.items()
                ]
            if self.resources:
                container["resources"] = self.resources
            predictor["containers"] = [container]
        elif self.framework:
            framework_spec: dict[str, Any] = {}
            if self.storage_uri:
                framework_spec["storageUri"] = self.storage_uri
            if self.resources:
                framework_spec["resources"] = self.resources
            predictor[self.framework] = framework_spec

        return predictor


@dataclass
class ComponentServices:
    """Collection of InferenceService specs for a pipeline.

    Attributes:
        services: List of InferenceServiceSpec instances.
    """

    services: list[InferenceServiceSpec] = field(default_factory=list)

    def add(self, spec: InferenceServiceSpec) -> None:
        """Add an InferenceService specification."""
        self.services.append(spec)
        logger.info("Added component service: %s (%s)", spec.name, spec.framework or "custom")

    def to_manifests(self) -> list[dict]:
        """Generate manifests for all component services."""
        return [svc.to_manifest() for svc in self.services]

    @property
    def service_names(self) -> list[str]:
        """Return the names of all registered services."""
        return [svc.name for svc in self.services]
