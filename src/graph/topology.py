"""
Graph topology definitions for KServe InferenceGraph.

Provides data models for the four routing patterns supported by InferenceGraph:
Sequence, Ensemble, Splitter, and Switch.
"""

from __future__ import annotations

import enum
import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


class NodeType(str, enum.Enum):
    """Router types supported by InferenceGraph nodes."""

    SEQUENCE = "Sequence"
    ENSEMBLE = "Ensemble"
    SPLITTER = "Splitter"
    SWITCH = "Switch"

    def __str__(self) -> str:
        return self.value


@dataclass
class InferenceTarget:
    """A target for an inference step - either an InferenceService or a URL.

    Exactly one of ``service_name``, ``service_url``, or ``node_name`` must be set.

    Attributes:
        service_name: Name of an InferenceService in the same namespace.
        service_url: Fully-qualified URL to an external inference endpoint.
        node_name: Name of another node within the same InferenceGraph.
    """

    service_name: Optional[str] = None
    service_url: Optional[str] = None
    node_name: Optional[str] = None

    def __post_init__(self) -> None:
        targets = [self.service_name, self.service_url, self.node_name]
        count = sum(1 for t in targets if t is not None)
        if count != 1:
            raise ValueError(
                "Exactly one of service_name, service_url, or node_name must be set. "
                f"Got {count} targets set."
            )

    def to_dict(self) -> dict:
        """Serialize to the InferenceGraph step target format."""
        if self.service_name:
            return {"serviceName": self.service_name}
        if self.service_url:
            return {"serviceUrl": self.service_url}
        return {"nodeName": self.node_name}


@dataclass
class InferenceStep:
    """A single step within an InferenceGraph node.

    Attributes:
        target: The inference target (service, URL, or node).
        name: Optional step name (required for Ensemble to key responses).
        data: Data forwarding mode - ``$request`` or ``$response``.
        weight: Traffic weight for Splitter nodes (must sum to 100 across steps).
        condition: GJSON condition expression for Switch nodes.
        dependency: ``Hard`` or ``Soft`` - controls failure propagation.
    """

    target: InferenceTarget
    name: Optional[str] = None
    data: Optional[str] = None
    weight: Optional[int] = None
    condition: Optional[str] = None
    dependency: Optional[str] = None

    def to_dict(self) -> dict:
        """Serialize to the InferenceGraph step format."""
        result = self.target.to_dict()
        if self.name:
            result["name"] = self.name
        if self.data:
            result["data"] = self.data
        if self.weight is not None:
            result["weight"] = self.weight
        if self.condition:
            result["condition"] = self.condition
        if self.dependency:
            result["dependency"] = self.dependency
        return result


@dataclass
class InferenceNode:
    """A node in the InferenceGraph defining a routing pattern.

    Attributes:
        router_type: The routing pattern (Sequence, Ensemble, Splitter, Switch).
        steps: List of inference steps executed according to the router type.
    """

    router_type: NodeType
    steps: list[InferenceStep] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Serialize to the InferenceGraph node format."""
        return {
            "routerType": str(self.router_type),
            "steps": [step.to_dict() for step in self.steps],
        }


@dataclass
class GraphTopology:
    """Complete topology definition for a KServe InferenceGraph.

    Every graph must have a node named ``root``. Additional nodes can be added
    for complex multi-stage pipelines where nodes reference each other.

    Attributes:
        nodes: Mapping of node names to InferenceNode definitions.
        timeout_seconds: Optional timeout for the entire graph execution.
        min_replicas: Minimum router pod replicas.
        max_replicas: Maximum router pod replicas.
    """

    nodes: dict[str, InferenceNode] = field(default_factory=dict)
    timeout_seconds: Optional[int] = None
    min_replicas: Optional[int] = None
    max_replicas: Optional[int] = None

    def validate(self) -> list[str]:
        """Validate the graph topology.

        Returns:
            List of validation error messages. Empty if valid.
        """
        errors: list[str] = []

        if "root" not in self.nodes:
            errors.append("Graph must have a node named 'root'.")

        for node_name, node in self.nodes.items():
            if not node.steps:
                errors.append(f"Node '{node_name}' has no steps defined.")

            if node.router_type == NodeType.SPLITTER:
                total_weight = sum(
                    s.weight for s in node.steps if s.weight is not None
                )
                if total_weight != 100:
                    errors.append(
                        f"Splitter node '{node_name}' weights sum to "
                        f"{total_weight}, must be 100."
                    )

            if node.router_type == NodeType.SWITCH:
                for step in node.steps:
                    if not step.condition:
                        errors.append(
                            f"Switch node '{node_name}' has a step without a condition."
                        )

            if node.router_type == NodeType.ENSEMBLE:
                for step in node.steps:
                    if not step.name:
                        logger.warning(
                            "Ensemble node '%s' has a step without a name. "
                            "The response will be keyed by step index.",
                            node_name,
                        )

            # Validate node references
            for step in node.steps:
                if step.target.node_name and step.target.node_name not in self.nodes:
                    errors.append(
                        f"Step in node '{node_name}' references unknown node "
                        f"'{step.target.node_name}'."
                    )

        return errors

    def to_dict(self) -> dict:
        """Serialize to the InferenceGraph spec nodes format."""
        return {name: node.to_dict() for name, node in self.nodes.items()}
