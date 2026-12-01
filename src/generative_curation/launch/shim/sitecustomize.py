# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Import-time adjustments for running an as-run Marin entry point off Iris (see ``launch/local.py``).

Python imports ``sitecustomize`` at start-up when this directory is on ``PYTHONPATH``. Nothing happens unless
``GENCUR_LAUNCH_ACCELERATOR`` is set. A post-import hook then patches four as-run modules right after they load:

- ``experiments.scaling_law_sweeps.region_tracker``: the cell region's bucket becomes ``GENCUR_LAUNCH_DATA_ROOT``.
- ``marin.training.training``: the GCS region guard is skipped off TPU or with a data root, and the JAX compilation
  cache is passed in instead of the cluster's temp bucket.
- ``experiments.scaling_law_sweeps.run_curation_train_standalone``: on a GPU or CPU host, the TPU resource request
  becomes a GPU or CPU one.
- ``experiments.scaling_law_sweeps.data_curation_math``: only with the opt-in data options, a natural cell's training
  cache, the validation sets or the tokenizer are replaced.
"""

import dataclasses
import importlib.abc
import importlib.machinery
import logging
import os
import sys

PREFIX = "GENCUR_LAUNCH_"
ACCELERATOR = os.environ.get(PREFIX + "ACCELERATOR", "")
logger = logging.getLogger("gencur.launch")


def _patch_region_tracker(module) -> None:
    data_root = os.environ.get(PREFIX + "DATA_ROOT")
    if not data_root:
        return
    region = os.environ[PREFIX + "REGION"]
    module.REGION_TO_BUCKET[region] = data_root
    logger.info("gencur launch: region %s reads from %s", region, data_root)


def _patch_training(module) -> None:
    if ACCELERATOR != "tpu" or os.environ.get(PREFIX + "DATA_ROOT"):
        module.doublecheck_paths = lambda config: config
    original = module.resolve_training_env

    def resolve_training_env(base_env, resources):
        env = dict(base_env or {})
        cache = os.environ.get("JAX_COMPILATION_CACHE_DIR")
        if cache:
            env.setdefault("JAX_COMPILATION_CACHE_DIR", cache)
        return original(env, resources)

    module.resolve_training_env = resolve_training_env


def _patch_train_child(module) -> None:
    if ACCELERATOR not in ("gpu", "cpu"):
        return
    real = module.ResourceConfig

    class _HostResources:
        """Stands in for ``ResourceConfig`` where the child asks for its TPU slice."""

        @staticmethod
        def with_tpu(tpu_type, **kwargs):
            if ACCELERATOR == "cpu":
                return real.with_cpu()
            count = os.environ.get(PREFIX + "GPU_COUNT")
            if count is None:
                import jax  # noqa: PLC0415  (jax is only importable inside the Marin environment)

                count = jax.local_device_count()
            return real.with_gpu(os.environ.get(PREFIX + "GPU_TYPE", "auto"), count=int(count))

    module.ResourceConfig = _HostResources


def _patch_data(module) -> None:
    train_cache = os.environ.get(PREFIX + "TRAIN_CACHE")
    no_validation = os.environ.get(PREFIX + "VALIDATION") == "none"
    tokenizer = os.environ.get(PREFIX + "TOKENIZER")
    if not (train_cache or no_validation or tokenizer):
        return
    original = module.CurationMethod.as_lm_mixture_config

    def as_lm_mixture_config(
        self, region, with_uncheatable_eval=True, with_paloma=True, with_lima=True, batch_size=None
    ):
        keep = not no_validation
        config = original(
            self, region, with_uncheatable_eval and keep, with_paloma and keep, with_lima and keep, batch_size
        )
        if train_cache and self.name in config.components:
            component = config.components[self.name]
            source = dataclasses.replace(component.source, cache_dir=train_cache)
            component = dataclasses.replace(component, source=source, cache_dir=train_cache)
            config = dataclasses.replace(config, components={**config.components, self.name: component})
        if tokenizer:
            config = dataclasses.replace(config, tokenizer=tokenizer)
        return config

    module.CurationMethod.as_lm_mixture_config = as_lm_mixture_config


PATCHES = {
    "experiments.scaling_law_sweeps.region_tracker": _patch_region_tracker,
    "marin.training.training": _patch_training,
    "experiments.scaling_law_sweeps.run_curation_train_standalone": _patch_train_child,
    "experiments.scaling_law_sweeps.data_curation_math": _patch_data,
}


class _PatchLoader(importlib.abc.Loader):
    def __init__(self, loader, patch):
        self._loader, self._patch = loader, patch

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        self._patch(module)


class _PatchFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        patch = PATCHES.get(name)
        if patch is None:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None:
            return None
        spec.loader = _PatchLoader(spec.loader, patch)
        return spec


if ACCELERATOR:
    sys.meta_path.insert(0, _PatchFinder())
