"""Tests for graph topology validation and serialization."""

import pytest

from src.graph.topology import (
    GraphTopology,
    InferenceNode,
    InferenceStep,
    InferenceTarget,
    NodeType,
)
from src.graph.builder import InferenceGraphBuilder


class TestInferenceTarget:
    def test_requires_exactly_one_target(self):
        with pytest.raises(ValueError, match="Exactly one"):
            InferenceTarget()

    def test_rejects_multiple_targets(self):
        with pytest.raises(ValueError, match="Exactly one"):
            InferenceTarget(service_name="a", service_url="http://b")

    def test_service_name_to_dict(self):
        target = InferenceTarget(service_name="sklearn-iris")
        assert target.to_dict() == {"serviceName": "sklearn-iris"}

    def test_service_url_to_dict(self):
        target = InferenceTarget(service_url="http://example.com/predict")
        assert target.to_dict() == {"serviceUrl": "http://example.com/predict"}

    def test_node_name_to_dict(self):
        target = InferenceTarget(node_name="preprocessing")
        assert target.to_dict() == {"nodeName": "preprocessing"}


class TestGraphTopology:
    def test_validate_requires_root_node(self):
        topology = GraphTopology(nodes={
            "not-root": InferenceNode(
                router_type=NodeType.SEQUENCE,
                steps=[InferenceStep(target=InferenceTarget(service_name="a"))],
            )
        })
        errors = topology.validate()
        assert any("root" in e for e in errors)

    def test_validate_splitter_weights(self):
        topology = GraphTopology(nodes={
            "root": InferenceNode(
                router_type=NodeType.SPLITTER,
                steps=[
                    InferenceStep(target=InferenceTarget(service_name="a"), weight=30),
                    InferenceStep(target=InferenceTarget(service_name="b"), weight=50),
                ],
            )
        })
        errors = topology.validate()
        assert any("80" in e and "100" in e for e in errors)

    def test_validate_switch_requires_conditions(self):
        topology = GraphTopology(nodes={
            "root": InferenceNode(
                router_type=NodeType.SWITCH,
                steps=[
                    InferenceStep(target=InferenceTarget(service_name="a")),
                ],
            )
        })
        errors = topology.validate()
        assert any("condition" in e for e in errors)

    def test_validate_unknown_node_reference(self):
        topology = GraphTopology(nodes={
            "root": InferenceNode(
                router_type=NodeType.SEQUENCE,
                steps=[
                    InferenceStep(target=InferenceTarget(node_name="nonexistent")),
                ],
            )
        })
        errors = topology.validate()
        assert any("nonexistent" in e for e in errors)

    def test_valid_sequence_graph(self):
        topology = GraphTopology(nodes={
            "root": InferenceNode(
                router_type=NodeType.SEQUENCE,
                steps=[
                    InferenceStep(target=InferenceTarget(service_name="sklearn-iris")),
                    InferenceStep(target=InferenceTarget(service_name="xgboost-iris"), data="$request"),
                ],
            )
        })
        errors = topology.validate()
        assert errors == []


class TestInferenceGraphBuilder:
    def test_build_sequence(self):
        topology = (
            InferenceGraphBuilder()
            .add_sequence_node("root", [
                {"service_name": "sklearn-iris"},
                {"service_name": "xgboost-iris", "data": "$request"},
            ])
            .build()
        )
        assert "root" in topology.nodes
        assert topology.nodes["root"].router_type == NodeType.SEQUENCE
        assert len(topology.nodes["root"].steps) == 2

    def test_build_ensemble(self):
        topology = (
            InferenceGraphBuilder()
            .add_ensemble_node("root", [
                {"service_name": "sklearn-iris", "name": "sklearn-iris"},
                {"service_name": "xgboost-iris", "name": "xgboost-iris"},
            ])
            .build()
        )
        assert topology.nodes["root"].router_type == NodeType.ENSEMBLE

    def test_build_splitter(self):
        topology = (
            InferenceGraphBuilder()
            .add_splitter_node("root", [
                {"service_name": "sklearn-iris", "weight": 20},
                {"service_name": "xgboost-iris", "weight": 80},
            ])
            .build()
        )
        assert topology.nodes["root"].router_type == NodeType.SPLITTER

    def test_build_invalid_raises(self):
        with pytest.raises(ValueError, match="root"):
            InferenceGraphBuilder().add_sequence_node("not-root", [
                {"service_name": "a"},
            ]).build()
