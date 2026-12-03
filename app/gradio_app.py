"""Launch the EviRAG-Vision Gradio demo.

    python app/gradio_app.py --config configs/default.yaml [--share]

``--share`` creates a PUBLIC temporary link: only use it while demoing.
"""

from __future__ import annotations

import argparse

from evirag.config import add_config_arguments, config_from_args
from evirag.data.store import ensure_local_data
from evirag.pipeline import EviRAGPipeline
from evirag.ui import build_demo


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    parser.add_argument("--share", action="store_true", help="public temporary gradio.live link")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args(argv)

    cfg = config_from_args(args)
    ensure_local_data(cfg)
    pipe = EviRAGPipeline.from_config(cfg)
    build_demo(pipe).launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
