#!/usr/bin/env python3
"""
Deploy an InferenceGraph pipeline to a Kubernetes cluster.

Reads a graph configuration file, generates the required InferenceService
and InferenceGraph manifests, applies them to the cluster, and waits for
all components to become ready.

Usage:
    python scripts/deploy_pipeline.py --config config/graphs/sequence.yaml
    python scripts/deploy_pipeline.py --config config/graphs/ensemble.yaml --namespace my-ns
    python scripts/deploy_pipeline.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.graph.topology import (
    GraphTopology,
    InferenceNode,
    InferenceStep,
    InferenceTarget,
    NodeType,
)
from src.inference.service import ComponentServices, InferenceServiceSpec
from src.utils.kube import KubeClient
from src.utils.manifest import ManifestRenderer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: Path) -> dict:
    """Load a graph configuration YAML file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def build_services(config: dict) -> ComponentServices:
    """Build InferenceService specs from the config."""
    components = ComponentServices()
    namespace = config.get("namespace", "default")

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

    return components


def build_topology(config: dict) -> GraphTopology:
    """Build a GraphTopology from the config."""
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
        raise ValueError(f"Graph topology has {len(errors)} validation error(s).")

    return topology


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
        "--namespace",
        type=str,
        default=None,
        help="Kubernetes namespace (overrides config file).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("manifests/generated"),
        help="Directory to write generated manifests (default: manifests/generated).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate manifests without applying to cluster.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Timeout in seconds for waiting on readiness (default: 300).",
    )
    parser.add_argument(
        "--kubeconfig",
        type=str,
        default=None,
        help="Path to kubeconfig file.",
    )
    args = parser.parse_args()

    logger.info("Loading configuration from %s", args.config)
    config = load_config(args.config)

    namespace = args.namespace or config.get("namespace", "default")
    graph_name = config["graph_name"]

    # Step 1: Build component InferenceService manifests
    logger.info("Step 1: Building component InferenceService specifications...")
    components = build_services(config)
    service_manifests = components.to_manifests()
    logger.info("  Created %d InferenceService manifest(s): %s", len(service_manifests), components.service_names)

    # Step 2: Build graph topology
    logger.info("Step 2: Building graph topology...")
    topology = build_topology(config)
    logger.info("  Graph type: %s", config.get("graph_type", "Custom"))
    logger.info("  Nodes: %s", list(topology.nodes.keys()))

    # Step 3: Render InferenceGraph manifest
    logger.info("Step 3: Rendering InferenceGraph manifest...")
    renderer = ManifestRenderer(namespace=namespace)
    graph_manifest = renderer.render_inference_graph(graph_name, topology, namespace)

    all_manifests = service_manifests + [graph_manifest]

    # Write manifests to disk
    output_path = args.output_dir / f"{graph_name}.yaml"
    renderer.write_manifests(all_manifests, output_path)
    logger.info("  Manifests written to %s", output_path)

    if args.dry_run:
        logger.info("Dry run complete. Manifests generated but not applied.")
        print("\n--- Generated Manifests ---")
        print(renderer.render_multi_document(all_manifests))
        return

    # Step 4: Apply to cluster
    logger.info("Step 4: Applying manifests to Kubernetes cluster...")
    kube = KubeClient(namespace=namespace, kubeconfig=args.kubeconfig)

    if not kube.apply_manifest(output_path):
        logger.error("Failed to apply manifests.")
        sys.exit(1)

    # Step 5: Wait for readiness
    logger.info("Step 5: Waiting for components to become ready...")
    for svc_name in components.service_names:
        if not kube.wait_for_inference_service(svc_name, timeout=args.timeout):
            logger.error("InferenceService '%s' did not become ready.", svc_name)
            sys.exit(1)

    graph_url = kube.wait_for_inference_graph(graph_name, timeout=args.timeout)
    if not graph_url:
        logger.error("InferenceGraph '%s' did not become ready.", graph_name)
        sys.exit(1)

    logger.info("Pipeline deployed successfully!")
    logger.info("  Graph URL: %s", graph_url)
    logger.info("  Test with: curl %s -d @manifests/examples/iris-input.json", graph_url)


if __name__ == "__main__":
    main()
