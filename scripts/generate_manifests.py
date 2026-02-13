#!/usr/bin/env python3
"""
Generate Kubernetes YAML manifests for InferenceGraph pipelines.

Reads a graph configuration file and outputs the corresponding
InferenceService + InferenceGraph YAML manifests to stdout or a file.

Usage:
    python scripts/generate_manifests.py --config config/graphs/sequence.yaml
    python scripts/generate_manifests.py --config config/graphs/ensemble.yaml --output manifests/generated/ensemble.yaml
    python scripts/generate_manifests.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.graph.topology import (
    GraphTopology,
    InferenceNode,
    InferenceStep,
    InferenceTarget,
    NodeType,
)
from src.inference.service import ComponentServices, InferenceServiceSpec
from src.utils.manifest import ManifestRenderer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the graph configuration YAML file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output file path. Prints to stdout if not specified.",
    )
    parser.add_argument(
        "--namespace",
        type=str,
        default=None,
        help="Kubernetes namespace (overrides config file).",
    )
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    namespace = args.namespace or config.get("namespace", "default")
    graph_name = config["graph_name"]

    # Build service manifests
    components = ComponentServices()
    for svc_def in config.get("services", []):
        spec = InferenceServiceSpec(
            name=svc_def["name"],
            framework=svc_def.get("framework"),
            storage_uri=svc_def.get("storage_uri"),
            namespace=namespace,
            min_replicas=svc_def.get("min_replicas"),
            container_image=svc_def.get("container_image"),
            container_env=svc_def.get("container_env"),
        )
        components.add(spec)

    service_manifests = components.to_manifests()

    # Build topology
    nodes = {}
    for node_name, node_def in config.get("nodes", {}).items():
        router_type = NodeType(node_def["router_type"])
        steps = []
        for step_def in node_def.get("steps", []):
            target = InferenceTarget(
                service_name=step_def.get("service_name"),
                service_url=step_def.get("service_url"),
                node_name=step_def.get("node_name"),
            )
            step = InferenceStep(
                target=target,
                name=step_def.get("name"),
                data=step_def.get("data"),
                weight=step_def.get("weight"),
                condition=step_def.get("condition"),
                dependency=step_def.get("dependency"),
            )
            steps.append(step)
        nodes[node_name] = InferenceNode(router_type=router_type, steps=steps)

    topology = GraphTopology(nodes=nodes)
    errors = topology.validate()
    if errors:
        for err in errors:
            logger.error("Validation error: %s", err)
        sys.exit(1)

    # Render manifests
    renderer = ManifestRenderer(namespace=namespace)
    graph_manifest = renderer.render_inference_graph(graph_name, topology, namespace)
    all_manifests = service_manifests + [graph_manifest]

    output_yaml = renderer.render_multi_document(all_manifests)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output_yaml)
        logger.info("Wrote manifests to %s", args.output)
    else:
        print(output_yaml)


if __name__ == "__main__":
    main()
