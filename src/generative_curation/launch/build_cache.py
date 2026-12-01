# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tokenize text files into a Levanter cache that ``gencur launch --train-cache`` can train on.

Runs inside the pinned Marin checkout's environment (it imports Levanter), with the same cache layout the paper's
``tokenized/`` caches use:

    cd third_party/marin-rerun && .venv/bin/python ../../src/generative_curation/launch/build_cache.py \\
        --input 'data/*.parquet' --cache-dir /data/marin/tokenized/my_corpus --tokenizer marin-community/marin-tokenizer
"""

import argparse
import glob
import logging

from fray.current_client import set_current_client
from fray.local_backend import LocalClient
from levanter.data.text.datasets import DatasetComponent, LMMixtureDatasetConfig, UrlDatasetSourceConfig
from levanter.data.text.formats import TextLmDatasetFormat

COMPONENT = "data"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input", required=True, help="glob of .parquet, .jsonl or .txt files")
    parser.add_argument("--cache-dir", required=True, help="where the cache is written (local path or bucket URI)")
    parser.add_argument("--tokenizer", required=True, help="Hugging Face tokenizer name or path")
    parser.add_argument("--text-key", default="text", help="the text field of each record")
    args = parser.parse_args()

    urls = sorted(glob.glob(args.input))
    if not urls:
        raise SystemExit(f"no files match {args.input!r}")
    text_format = TextLmDatasetFormat(text_key=args.text_key)
    source = UrlDatasetSourceConfig(
        cache_dir=args.cache_dir, train_urls=urls, validation_urls=[], format=text_format, tags=[COMPONENT]
    )
    config = LMMixtureDatasetConfig(
        tokenizer=args.tokenizer,
        components={COMPONENT: DatasetComponent(source=source, cache_dir=args.cache_dir, format=text_format)},
        train_weights={COMPONENT: 1.0},
        auto_build_caches=True,
    )
    # Tokenize in this process. Inside an Iris job, Zephyr would otherwise hand the work to worker jobs on other
    # machines, which cannot read local input paths.
    with set_current_client(LocalClient()):
        cache = config.build_caches("train")[COMPONENT]
    print(f"cache {args.cache_dir}: {len(urls)} files, {cache.ledger.total_num_rows} documents")


if __name__ == "__main__":
    main()
