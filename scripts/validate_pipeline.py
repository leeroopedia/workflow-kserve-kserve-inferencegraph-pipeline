#!/usr/bin/env python3
"""
Validate a deployed InferenceGraph pipeline by sending test requests.

Sends prediction requests to a deployed InferenceGraph and verifies
the response matches the expected format for the graph type.

Usage:
    python scripts/validate_pipeline.py --url http://model-chainer.default.example.com --type sequence
    python scripts/validate_pipeline.py --url http://ensemble-model.default.example.com --type ensemble --models sklearn-iris,xgboost-iris
    python scripts/validate_pipeline.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.inference.validator import PipelineValidator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_IRIS_INPUT = {
    "instances": [
        [6.8, 2.8, 4.8, 1.4],
        [6.0, 3.4, 4.5, 1.6],
    ]
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--url",
        type=str,
        required=True,
        help="URL of the deployed InferenceGraph.",
    )
    parser.add_argument(
        "--type",
        type=str,
        choices=["sequence", "ensemble", "splitter", "switch"],
        required=True,
        help="Type of graph to validate.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to input JSON file. Uses default Iris input if not specified.",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Comma-separated model names for ensemble validation.",
    )
    parser.add_argument(
        "--num-requests",
        type=int,
        default=20,
        help="Number of requests for splitter distribution test (default: 20).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=30,
        help="Request timeout in seconds (default: 30).",
    )
    parser.add_argument(
        "--wait",
        action="store_true",
        help="Wait for the graph to become ready before validating.",
    )
    parser.add_argument(
        "--host-header",
        type=str,
        default=None,
        help="Custom Host header for routing (e.g., model-chainer.default.example.com).",
    )
    args = parser.parse_args()

    # Load input data
    if args.input:
        with open(args.input) as f:
            input_data = json.load(f)
    else:
        input_data = DEFAULT_IRIS_INPUT

    headers = {"Content-Type": "application/json"}
    if args.host_header:
        headers["Host"] = args.host_header

    validator = PipelineValidator(
        graph_url=args.url,
        timeout=args.timeout,
        headers=headers,
    )

    if args.wait:
        logger.info("Waiting for graph endpoint to become ready...")
        if not validator.wait_for_ready():
            logger.error("Graph endpoint did not become ready.")
            sys.exit(1)

    logger.info("Validating %s graph at %s", args.type, args.url)

    if args.type == "sequence":
        success = validator.validate_sequence(input_data)
    elif args.type == "ensemble":
        if not args.models:
            logger.error("--models is required for ensemble validation.")
            sys.exit(1)
        model_names = [m.strip() for m in args.models.split(",")]
        success = validator.validate_ensemble(input_data, model_names)
    elif args.type == "splitter":
        distribution = validator.validate_splitter(input_data, args.num_requests)
        success = len(distribution) > 0
        if success:
            print("\nTraffic distribution:")
            for sig, count in distribution.items():
                pct = (count / args.num_requests) * 100
                print(f"  Response variant: {count}/{args.num_requests} ({pct:.0f}%)")
    elif args.type == "switch":
        try:
            result = validator.send_request(input_data)
            success = result is not None
            if success:
                print(f"\nSwitch routed to: {json.dumps(result, indent=2)}")
        except Exception as e:
            logger.error("Switch validation failed: %s", e)
            success = False

    if success:
        logger.info("Validation PASSED.")
    else:
        logger.error("Validation FAILED.")
        sys.exit(1)


if __name__ == "__main__":
    main()
