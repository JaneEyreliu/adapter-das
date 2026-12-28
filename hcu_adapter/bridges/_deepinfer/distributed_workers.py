# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Externally launched CP workers for DeepInfer 53934847."""

import os

from hcu_adapter.infra import registry

_installed = False


def install():
    global _installed
    if _installed:
        return
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_world = int(os.environ["LOCAL_WORLD_SIZE"])
    if (world, local_world) != (8, 4) or not 0 <= rank < world or local_rank != rank % local_world:
        raise ValueError("DeepInfer external workers require two ordered nodes of four ranks")
    if not os.environ.get("MASTER_ADDR") or not 50 < int(os.environ["MASTER_PORT"]) <= 65535:
        raise ValueError("DeepInfer requires a master address and a port in [51, 65535]")
    if not registry.get("deepinfer._C"):
        raise RuntimeError("Install the DeepInfer HCU runtime before installing external workers")

    from deepinfer.distributed.shm_broadcast import MessageQueue
    from deepinfer.engine.llm_engine import LLMEngine
    from deepinfer.entrypoints import llm
    from deepinfer.model_executor.parallel_utils import parallel_state
    from deepinfer.utils import get_distributed_init_method
    from deepinfer.worker.runtime_config import expose_all_gpus_to_cuda_driver
    from deepinfer.worker.worker import EngineCallbacks, Worker
    from hcu_adapter.kernels.deepep_dtk import EPBuffer, EngramBuffer

    # DeepInfer opens its own TCP store on MASTER_PORT - 50.
    os.environ.pop("TORCHELASTIC_USE_AGENT_STORE", None)

    class DistributedMessageQueue(MessageQueue):
        @staticmethod
        def create_from_process_group(pg, buffer_size):
            # CP8 spans both nodes even when their containers share a hostname.
            return MessageQueue(None, pg.rank() == 0, remote_group=pg)

    class DistributedEngine(LLMEngine):
        @classmethod
        def from_engine_args(cls, engine_args):
            if (engine_args.context_parallel_size, engine_args.expert_parallel_size,
                engine_args.engram_parallel_size, engine_args.data_parallel_size,
                engine_args.engine_rank) != (8, 8, 8, 1, 0):
                raise ValueError("External workers require one CP8/EP8/Engram8 engine")
            if rank == 0:
                return super().from_engine_args(engine_args)
            model, cache, parallel, scheduler = engine_args.create_engine_configs()
            expose_all_gpus_to_cuda_driver()
            Worker(engine_args.engine_type, model, parallel, scheduler, cache, local_rank,
                   rank, get_distributed_init_method(parallel), False)
            raise RuntimeError("Non-driver DeepInfer worker returned from its command loop")

        def _init_workers(self):
            callbacks = EngineCallbacks(post_process_fn=self.post_process,
                                        pre_sampler_sync_fn=self.pre_sampler_sync)
            self.driver_worker = Worker(
                self.engine_type, self.model_config, self.parallel_config,
                self.scheduler_config, self.cache_config, local_rank, rank,
                get_distributed_init_method(self.parallel_config), True, engine_callbacks=callbacks,
            )

    registry.replace(parallel_state, "MessageQueue", DistributedMessageQueue, namespace=__name__, expected=MessageQueue)
    registry.replace(llm, "LLMEngine", DistributedEngine, namespace=__name__, expected=LLMEngine)
    EPBuffer.external_node_rank = rank // local_world
    # The pinned GPU Engram loader releases its own references after write().
    EngramBuffer.retain_gpu_storage = True
    _installed = True
