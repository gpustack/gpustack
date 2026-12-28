import argparse
import asyncio

from gpustack.cmd.start import parse_args, start_cmd_options
from gpustack.logging import setup_application_logging
from gpustack.utils.task import run_asyncio


def setup_trace_ingest_cmd(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "serve-traces", help="Receive authenticated Worker traces for Tempo."
    )
    start_cmd_options(parser)
    parser.set_defaults(func=run)


def run(args: argparse.Namespace) -> None:
    from gpustack.trace_ingest import serve_trace_ingest

    cfg = parse_args(args, for_ingest=True)
    setup_application_logging(cfg, "trace-ingest")
    try:
        run_asyncio(serve_trace_ingest(cfg))
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
