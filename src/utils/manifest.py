"""
YAML manifest rendering for InferenceGraph and InferenceService resources.

Converts Python data structures into properly formatted Kubernetes YAML
manifests ready for ``kubectl apply``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import yaml

from src.graph.topology import GraphTopology

logger = logging.getLogger(__name__)


class ManifestRenderer:
    """Renders Kubernetes YAML manifests for InferenceGraph pipelines.

    Attributes:
        namespace: Default Kubernetes namespace for generated manifests.
    """

    def __init__(self, namespace: str = "default") -> None:
        self.namespace = namespace

    def render_inference_graph(
        self,
        name: str,
        topology: GraphTopology,
        namespace: Optional[str] = None,
    ) -> dict[str, Any]:
        """Render an InferenceGraph manifest from a topology.

        Args:
            name: Name of the InferenceGraph resource.
            topology: The graph topology definition.
            namespace: Override for the target namespace.

        Returns:
            Dictionary representing the InferenceGraph manifest.
        """
        ns = namespace or self.namespace
        manifest: dict[str, Any] = {
            "apiVersion": "serving.kserve.io/v1alpha1",
            "kind": "InferenceGraph",
            "metadata": {
                "name": name,
                "namespace": ns,
            },
            "spec": {
                "nodes": topology.to_dict(),
            },
        }

        if topology.timeout_seconds is not None:
            manifest["spec"]["timeoutSeconds"] = topology.timeout_seconds
        if topology.min_replicas is not None:
            manifest["spec"]["minReplicas"] = topology.min_replicas
        if topology.max_replicas is not None:
            manifest["spec"]["maxReplicas"] = topology.max_replicas

        return manifest

    def render_multi_document(
        self,
        manifests: list[dict[str, Any]],
    ) -> str:
        """Render multiple manifests as a multi-document YAML string.

        Args:
            manifests: List of manifest dictionaries.

        Returns:
            YAML string with ``---`` separators between documents.
        """
        parts = []
        for manifest in manifests:
            parts.append(yaml.dump(manifest, default_flow_style=False, sort_keys=False))
        return "---\n".join(parts)

    def write_manifests(
        self,
        manifests: list[dict[str, Any]],
        output_path: Path,
    ) -> None:
        """Write manifests to a YAML file.

        Args:
            manifests: List of manifest dictionaries.
            output_path: File path to write the YAML output.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        content = self.render_multi_document(manifests)
        output_path.write_text(content)
        logger.info("Wrote %d manifest(s) to %s", len(manifests), output_path)
