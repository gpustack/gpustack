import argparse
import sys
from multiprocessing import freeze_support

from gpustack.cmd.info import setup_info_cmd
from gpustack.cmd.version import setup_version_cmd


def _setup_runtime_commands(subparsers: argparse._SubParsersAction) -> None:
    from gpustack.cmd import setup_start_cmd, setup_reload_config_cmd
    from gpustack.cmd.db_migration import setup_migrate_cmd
    from gpustack.cmd.download_tools import setup_download_tools_cmd
    from gpustack.cmd.images import setup_images_cmd
    from gpustack.cmd.reset_admin_password import setup_reset_admin_password_cmd
    from gpustack.cmd.prerun import setup_prerun_cmd
    from gpustack.cmd.usage_ingest import setup_usage_ingest_cmd
    from gpustack.cmd.start import setup_trace_ingest_cmd

    setup_start_cmd(subparsers)
    setup_reload_config_cmd(subparsers)
    setup_download_tools_cmd(subparsers)
    setup_migrate_cmd(subparsers)
    setup_images_cmd(subparsers)
    setup_prerun_cmd(subparsers)
    setup_usage_ingest_cmd(subparsers)
    setup_trace_ingest_cmd(subparsers)
    setup_reset_admin_password_cmd(subparsers)


def main():
    parser = argparse.ArgumentParser(
        description="GPUStack",
        conflict_handler="resolve",
        add_help=True,
        formatter_class=lambda prog: argparse.HelpFormatter(
            prog, max_help_position=55, indent_increment=2, width=200
        ),
    )
    subparsers = parser.add_subparsers(
        help="sub-command help",
        metavar='{start,reload-config,list-images,save-images,copy-images,load-images,reset-admin-password,info,version}',
    )

    if sys.argv[1:2] == ["serve-traces"]:
        from gpustack.cmd.start import setup_trace_ingest_cmd

        setup_trace_ingest_cmd(subparsers)
    elif len(sys.argv) < 2 or sys.argv[1] not in {"info", "version"}:
        _setup_runtime_commands(subparsers)
    setup_info_cmd(subparsers)
    setup_version_cmd(subparsers)

    args = parser.parse_args()
    if hasattr(args, "func"):
        if isinstance(args.func, type):
            args.func(args).run()
        else:
            args.func(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    # When using multiprocessing with 'spawn' mode, freeze_support() must be called in the main module
    # to ensure the main process environment is correctly initialized when child processes are spawned.
    # See: https://docs.python.org/3/library/multiprocessing.html#the-spawn-and-forkserver-start-methods
    freeze_support()
    main()
