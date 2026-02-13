# KServe InferenceGraph Pipeline

> Build multi-model inference pipelines using KServe InferenceGraph with sequence, ensemble, splitter, and switch routing patterns.

## Overview

### What is this?

This project provides tooling to construct and deploy multi-model inference pipelines on Kubernetes using KServe's InferenceGraph custom resource. Instead of sending requests to a single model, an InferenceGraph lets you chain, ensemble, split, or conditionally route requests across multiple models in a single pipeline.

### Why use this?

Production ML systems often require more than a single model to produce a prediction. You might need to chain a preprocessing model with a classifier, combine predictions from multiple models for better accuracy, A/B test different model versions with weighted traffic, or route to different models based on request content. Without InferenceGraph, you'd have to build and maintain custom routing logic, handle parallel fan-out, manage error propagation, and wire together multiple service endpoints manually.

### When to use this?

Use this workflow when your inference pipeline involves multiple models working together to produce a final result.

**Example use cases:**
- **Model chaining** (Sequence): Classification followed by entity extraction, or detection followed by feature extraction
- **Model ensembles** (Ensemble): Combine predictions from sklearn and xgboost models for better accuracy
- **A/B testing** (Splitter): Route 80% of traffic to production model, 20% to candidate model
- **Conditional routing** (Switch): Route requests to different models based on input content using GJSON conditions

---

## Quick Start

### Prerequisites

- Python 3.10+
- A Kubernetes cluster with [KServe](https://kserve.github.io/website/) installed (v0.11+)
- `kubectl` configured to access your cluster
- `pip` for installing Python dependencies

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-kserve-kserve-inferencegraph-pipeline.git
cd workflow-kserve-kserve-inferencegraph-pipeline
pip install -r requirements.txt
```

### Basic Usage

Generate Kubernetes manifests for a sequence pipeline:

```bash
python scripts/generate_manifests.py --config config/graphs/sequence.yaml
```

Deploy a complete pipeline to your cluster:

```bash
python scripts/deploy_pipeline.py --config config/graphs/ensemble.yaml
```

Generate manifests without applying (dry run):

```bash
python scripts/deploy_pipeline.py --config config/graphs/splitter.yaml --dry-run
```

---

## Project Structure

```
workflow-kserve-kserve-inferencegraph-pipeline/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── graphs/                  # Graph topology configurations
│   │   ├── sequence.yaml        # Sequence (model chaining) example
│   │   ├── ensemble.yaml        # Ensemble (parallel fan-out) example
│   │   ├── splitter.yaml        # Splitter (weighted routing) example
│   │   └── switch.yaml          # Switch (conditional routing) example
│   └── services/
│       └── iris_models.yaml     # Shared InferenceService definitions
├── src/
│   ├── __init__.py
│   ├── graph/                   # Graph topology and builder
│   │   ├── __init__.py
│   │   ├── topology.py          # Node types, steps, and validation
│   │   └── builder.py           # Fluent API for constructing graphs
│   ├── inference/               # InferenceService specs and validation
│   │   ├── __init__.py
│   │   ├── service.py           # InferenceService manifest builder
│   │   └── validator.py         # Pipeline response validation
│   └── utils/                   # Manifest rendering and Kubernetes client
│       ├── __init__.py
│       ├── manifest.py          # YAML manifest generation
│       └── kube.py              # kubectl wrapper for deploy/wait
├── scripts/
│   ├── deploy_pipeline.py       # End-to-end deploy (build + apply + wait)
│   ├── generate_manifests.py    # Generate YAML manifests only
│   └── validate_pipeline.py     # Send test requests and validate responses
├── manifests/
│   └── examples/
│       └── iris-input.json      # Sample Iris dataset input for testing
└── tests/
    └── test_topology.py         # Unit tests for graph topology
```

**Why this structure?** InferenceGraph pipelines involve three distinct concerns: defining the graph topology (routing pattern), specifying the component models (InferenceServices), and deploying/validating the result. The `src/` package separates these into `graph/`, `inference/`, and `utils/` modules. Configuration lives in `config/` with ready-to-use examples for each of the four routing patterns.

---

## Configuration

Each graph is defined by a YAML configuration file in `config/graphs/`. The config specifies the component InferenceServices and the graph topology.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `graph_name` | Name of the InferenceGraph Kubernetes resource | Required |
| `graph_type` | Routing pattern: `Sequence`, `Ensemble`, `Splitter`, `Switch` | Required |
| `namespace` | Target Kubernetes namespace | `default` |
| `services[].name` | InferenceService name | Required |
| `services[].framework` | Model framework (`sklearn`, `xgboost`, `tensorflow`, etc.) | — |
| `services[].storage_uri` | Model artifact URI (`gs://`, `s3://`, `hf://`) | — |
| `nodes.root.router_type` | Router type for the root node | Required |
| `nodes.root.steps[].service_name` | Target InferenceService name | — |
| `nodes.root.steps[].weight` | Traffic weight (Splitter only, must sum to 100) | — |
| `nodes.root.steps[].condition` | GJSON condition expression (Switch only) | — |
| `nodes.root.steps[].data` | Data forwarding: `$request` or `$response` | — |

---

## Detailed Usage

### Step-by-Step Guide

The pipeline follows five steps from the KServe InferenceGraph workflow:

#### 1. Deploy Component InferenceServices

Each model in the graph must be deployed as a standalone InferenceService first. The config file defines these under the `services` key:

```yaml
services:
  - name: sklearn-iris
    framework: sklearn
    storage_uri: "gs://kfserving-examples/models/sklearn/1.0/model"
  - name: xgboost-iris
    framework: xgboost
    storage_uri: "gs://kfserving-examples/models/xgboost/iris"
```

#### 2. Design the Graph Topology

Choose a routing pattern based on your use case:

- **Sequence**: Steps execute in order. Each step receives either the original request (`$request`) or the previous step's response (`$response`).
- **Ensemble**: All steps execute in parallel. Responses are merged into a JSON object keyed by step name.
- **Splitter**: Each request is routed to one step based on configured weights (must sum to 100).
- **Switch**: The first step whose GJSON condition matches the input receives the request.

#### 3. Write the InferenceGraph Spec

Define the graph topology in the config's `nodes` section:

```yaml
# Ensemble example
nodes:
  root:
    router_type: Ensemble
    steps:
      - service_name: sklearn-iris
        name: sklearn-iris
      - service_name: xgboost-iris
        name: xgboost-iris
```

#### 4. Apply to Kubernetes

```bash
python scripts/deploy_pipeline.py --config config/graphs/ensemble.yaml
```

This generates the manifests, applies them to the cluster, and waits for all components to become ready.

#### 5. Validate the Pipeline

```bash
# Validate a sequence graph
python scripts/validate_pipeline.py \
  --url http://model-chainer.default.example.com \
  --type sequence

# Validate an ensemble graph
python scripts/validate_pipeline.py \
  --url http://ensemble-model.default.example.com \
  --type ensemble \
  --models sklearn-iris,xgboost-iris

# Or test directly with curl
curl http://ensemble-model.default.example.com -d @manifests/examples/iris-input.json
```

**Expected outputs by graph type:**

| Type | Expected Response Format |
|------|-------------------------|
| Sequence | `{"predictions": [1, 1]}` (from last step) |
| Ensemble | `{"sklearn-iris": {"predictions": [1, 1]}, "xgboost-iris": {"predictions": [1, 1]}}` |
| Splitter | `{"predictions": [1, 1]}` (from weight-selected step) |
| Switch | Response from the condition-matched step |

### Advanced Options

```bash
# Generate manifests only (no cluster required)
python scripts/generate_manifests.py --config config/graphs/sequence.yaml --output manifests/generated/sequence.yaml

# Deploy with custom namespace and timeout
python scripts/deploy_pipeline.py --config config/graphs/ensemble.yaml --namespace ml-serving --timeout 600

# Validate with custom Host header (for Istio ingress)
python scripts/validate_pipeline.py \
  --url http://192.168.1.100:80 \
  --host-header ensemble-model.default.example.com \
  --type ensemble \
  --models sklearn-iris,xgboost-iris

# Test splitter traffic distribution
python scripts/validate_pipeline.py \
  --url http://splitter-model.default.example.com \
  --type splitter \
  --num-requests 100
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project uses type hints throughout and follows standard Python conventions. Use `ruff` or `flake8` for linting:

```bash
pip install ruff
ruff check src/ scripts/ tests/
```

---

## References

- [KServe InferenceGraph Documentation](https://kserve.github.io/website/docs/modelserving/inference_graph)
- [KServe GitHub Repository](https://github.com/kserve/kserve)
- [GJSON Syntax Reference](https://github.com/tidwall/gjson/blob/master/SYNTAX.md) (used in Switch conditions)
- [KServe InferenceGraph API Types](https://github.com/kserve/kserve/blob/master/pkg/apis/serving/v1alpha1/inference_graph.go)

---

## License

Apache License 2.0
