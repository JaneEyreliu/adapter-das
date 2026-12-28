# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Host row metadata for eager PCP MoE with a padded activation extent."""

REPLAY_LIVE_ROWS = "hcu_dsv41_pcp_replay_live_rows"


def trim_replay_moe_padding(context, output, hidden_states, topk_ids, topk_weights):
    """Expose only the compact replay rows to a routed-expert backend.

    Keep the output shape seen by Core. The caller must choose and launch
    collective tiles using the common padded extent, including on empty ranks.
    """
    rows = hidden_states.shape[0]
    live = context.additional_kwargs.get(REPLAY_LIVE_ROWS, rows)
    if live == rows:
        return output, hidden_states, topk_ids, topk_weights
    if not 0 <= live < rows:
        raise ValueError("PCP replay live rows exceed the local MoE input")
    output[live:].zero_()
    return output[:live], hidden_states[:live], topk_ids[:live], topk_weights[:live]
