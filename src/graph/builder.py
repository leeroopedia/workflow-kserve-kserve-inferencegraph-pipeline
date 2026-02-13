"""
Builder for constructing InferenceGraph topologies.

Provides a fluent API for building common graph patterns (sequence, ensemble,
splitter, switch) without manually constructing node/step objects.
"""

from __future__ import annotations

import logging
from typing import Optional

from src.graph.topology import (
    GraphTopology,
    InferenceNode,
    InferenceStep,
    InferenceTarget,
    NodeType,
)

logger = logging.getLogger(__name__)


class InferenceGraphBuilder:
    """Fluent builder for constructing InferenceGraph topologies.

    Example:
        >>> builder = InferenceGraphBuilder()
        >>> topology = (
        ...     builder
        ...     .add_sequence_node("root", [
        ...         {"service_name": "sklearn-iris"},
        ...         {"service_name": "xgboost-iris", "data": "$request"},
        ...     ])
        ...     .build()
        ... )
    """

    def __init__(self) -> None:
        self._nodes: dict[str, InferenceNode] = {}

    def add_sequence_node(
        self,
        name: str,
        steps: list[dict],
    ) -> InferenceGraphBuilder:
        """Add a Sequence node that chains steps in order.

        Args:
            name: Node name (use ``root`` for the entry point).
            steps: List of step definitions. Each dict should contain target
                keys (``service_name``, ``service_url``, or ``node_name``) and
                optionally ``data`` (``$request`` or ``$response``).

        Returns:
            Self for method chaining.
        """
        node = InferenceNode(router_type=NodeType.SEQUENCE)
        for step_def in steps:
            node.steps.append(self._make_step(step_def))
        self._nodes[name] = node
        return self

    def add_ensemble_node(
        self,
        name: str,
        steps: list[dict],
    ) -> InferenceGraphBuilder:
        """Add an Ensemble node that fans out to all steps in parallel.

        Args:
            name: Node name.
            steps: List of step definitions. Each should include a ``name``
                key to label the response.

        Returns:
            Self for method chaining.
        """
        node = InferenceNode(router_type=NodeType.ENSEMBLE)
        for step_def in steps:
            node.steps.append(self._make_step(step_def))
        self._nodes[name] = node
        return self

    def add_splitter_node(
        self,
        name: str,
        steps: list[dict],
    ) -> InferenceGraphBuilder:
        """Add a Splitter node that distributes traffic by weight.

        Args:
            name: Node name.
            steps: List of step definitions. Each must include a ``weight`` key.
                Weights across all steps must sum to 100.

        Returns:
            Self for method chaining.
        """
        node = InferenceNode(router_type=NodeType.SPLITTER)
        for step_def in steps:
            node.steps.append(self._make_step(step_def))
        self._nodes[name] = node
        return self

    def add_switch_node(
        self,
        name: str,
        steps: list[dict],
    ) -> InferenceGraphBuilder:
        """Add a Switch node that routes based on GJSON conditions.

        Args:
            name: Node name.
            steps: List of step definitions. Each must include a ``condition``
                key with a GJSON expression.

        Returns:
            Self for method chaining.
        """
        node = InferenceNode(router_type=NodeType.SWITCH)
        for step_def in steps:
            node.steps.append(self._make_step(step_def))
        self._nodes[name] = node
        return self

    def build(self) -> GraphTopology:
        """Build and validate the graph topology.

        Returns:
            A validated GraphTopology instance.

        Raises:
            ValueError: If the graph fails validation.
        """
        topology = GraphTopology(nodes=self._nodes)
        errors = topology.validate()
        if errors:
            raise ValueError(
                "Invalid graph topology:\n" + "\n".join(f"  - {e}" for e in errors)
            )
        logger.info(
            "Built graph with %d node(s): %s",
            len(self._nodes),
            ", ".join(self._nodes.keys()),
        )
        return topology

    @staticmethod
    def _make_step(step_def: dict) -> InferenceStep:
        """Create an InferenceStep from a dictionary definition."""
        target = InferenceTarget(
            service_name=step_def.get("service_name"),
            service_url=step_def.get("service_url"),
            node_name=step_def.get("node_name"),
        )
        return InferenceStep(
            target=target,
            name=step_def.get("name"),
            data=step_def.get("data"),
            weight=step_def.get("weight"),
            condition=step_def.get("condition"),
            dependency=step_def.get("dependency"),
        )


def build_sequence_graph(
    services: list[str],
    graph_name: str = "model-chainer",
    data_mode: Optional[str] = None,
) -> tuple[GraphTopology, str]:
    """Build a simple sequence graph from a list of service names.

    Args:
        services: Ordered list of InferenceService names.
        graph_name: Name for the InferenceGraph resource.
        data_mode: Data forwarding for non-first steps (``$request`` or ``$response``).

    Returns:
        Tuple of (GraphTopology, graph_name).
    """
    steps = []
    for i, svc in enumerate(services):
        step_def: dict = {"service_name": svc}
        if data_mode and i > 0:
            step_def["data"] = data_mode
        steps.append(step_def)

    topology = InferenceGraphBuilder().add_sequence_node("root", steps).build()
    return topology, graph_name


def build_ensemble_graph(
    services: list[str],
    graph_name: str = "ensemble-model",
) -> tuple[GraphTopology, str]:
    """Build a simple ensemble graph from a list of service names.

    Args:
        services: List of InferenceService names to ensemble.
        graph_name: Name for the InferenceGraph resource.

    Returns:
        Tuple of (GraphTopology, graph_name).
    """
    steps = [{"service_name": svc, "name": svc} for svc in services]
    topology = InferenceGraphBuilder().add_ensemble_node("root", steps).build()
    return topology, graph_name


def build_splitter_graph(
    services_and_weights: list[tuple[str, int]],
    graph_name: str = "splitter-model",
) -> tuple[GraphTopology, str]:
    """Build a splitter graph from service names and weights.

    Args:
        services_and_weights: List of (service_name, weight) tuples.
            Weights must sum to 100.
        graph_name: Name for the InferenceGraph resource.

    Returns:
        Tuple of (GraphTopology, graph_name).
    """
    steps = [
        {"service_name": svc, "weight": w} for svc, w in services_and_weights
    ]
    topology = InferenceGraphBuilder().add_splitter_node("root", steps).build()
    return topology, graph_name
