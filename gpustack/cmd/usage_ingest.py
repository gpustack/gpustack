import argparse
import asyncio
import logging

from gpustack.cmd.start import parse_args, start_cmd_options
from gpustack.logging import setup_logging
from gpustack.usage_ingest import serve_usage_ingest
from gpustack.utils.task import run_asyncio

logger = logging.getLogger(__name__)


def setup_usage_ingest_cmd(subparsers: argparse._SubParsersAction):
    parser: argparse.ArgumentParser = subparsers.add_parser(
        "serve-usage",
        help="Run the gateway usage-report ingest service.",
        description=(
            "Run the gateway usage-report ingest service. Started by the "
            "container's usage-ingest s6 service, or as its own deployment "
            "alongside the server."
        ),
    )
    # The same options as ``gpustack start``: the service must derive the
    # same gateway token and database URL from the same arguments.
    start_cmd_options(parser)

    parser.set_defaults(func=run)


def run(args: argparse.Namespace):
    cfg = parse_args(args, for_usage_ingest=True)
    # What ``gpustack start`` does on this branch, so the two processes' logs
    # come out in the same format.
    setup_logging(cfg.debug)
    logger.info(f"Serving GPUStack usage ingest on port {cfg.usage_ingest_port}.")
    try:
        run_asyncio(serve_usage_ingest(cfg))
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
