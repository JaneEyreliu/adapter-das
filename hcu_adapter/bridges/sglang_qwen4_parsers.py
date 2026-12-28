# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Backport Qwen4 parser selection to SGLang hosts predating its parser support."""

from __future__ import annotations

from functools import wraps

from hcu_adapter.infra import post_import, registry


def _field(config, key):
    return config.get(key) if isinstance(config, dict) else getattr(config, key, None)


def _is_qwen4_checkpoint(config):
    text = _field(config, "text_config") or config
    return any(
        value in ("qwen4", "qwen4_moe", "qwen4_text", "qwen4_moe_text")
        for value in (
            _field(config, "model_type"),
            _field(config, "source_model_type"),
            _field(text, "model_type"),
            _field(text, "source_model_type"),
        )
    )


def _is_qwen4_template(ctx):
    return all(
        ctx.has_text(marker)
        for marker in (
            "Reasoning effort is set to ",
            "preserve_thinking",
            "<function=",
            "<parameter=",
        )
    )


def _add_rules(owner, detection):
    # TemplateManager caches these tuples with from-imports.
    modes = getattr(owner, "REASONING_MODE_RULES", ())
    if modes and not any(rule.name == "qwen4_reasoning_effort" for rule in modes):
        toggle = detection.ReasoningToggleConfig(
            toggle_param="enable_thinking", default_enabled=True
        )
        rule = detection.DetectionRule(
            "qwen4_reasoning_effort", toggle, _is_qwen4_template
        )
        owner.REASONING_MODE_RULES = (rule, *modes)
    for attr in ("REASONING_PARSER_RULES", "TOOL_CALL_PARSER_RULES"):
        rules = getattr(owner, attr, None)
        if rules is None or any(rule.value == "qwen4" for rule in rules):
            continue
        rule = detection.DetectionRule("qwen4", "qwen4", _is_qwen4_template)
        setattr(owner, attr, (rule, *rules))


def _detection(module):
    if hasattr(module, "is_qwen4_checkpoint") or not hasattr(module, "DetectionRule"):
        return
    _add_rules(module, module)
    original = getattr(module, "_architecture_auto_parsers", None)
    if original is None or getattr(original, "_hcu_qwen4", False):
        return

    @wraps(original)
    def resolve(server_args, needs):
        from sglang.srt.hf_transformers import get_config

        cfg = module.resolving_view(server_args)
        revision = getattr(cfg, "revision", None)
        try:
            config = get_config(
                cfg.model_path,
                trust_remote_code=cfg.trust_remote_code,
                revision=revision,
                model_config_parser=getattr(cfg, "model_config_parser", "auto"),
            )
        except (KeyError, ValueError):
            # Older Transformers has no Qwen4 AutoConfig class. Read metadata
            # only, without executing checkpoint code or registering a model.
            from transformers import PretrainedConfig

            config, _ = PretrainedConfig.get_config_dict(
                cfg.model_path, revision=revision
            )
            if not _is_qwen4_checkpoint(config):
                raise
        if not _is_qwen4_checkpoint(config):
            return original(server_args, needs)
        # Only resolve fields still on auto. The host publishes the result.
        return {name: "qwen4" for name in needs}

    resolve._hcu_qwen4 = True
    module._architecture_auto_parsers = resolve


def _template_manager(module):
    from sglang.srt.parser import template_detection

    if not hasattr(template_detection, "is_qwen4_checkpoint"):
        _add_rules(module, template_detection)


def _reasoning(module):
    detectors = module.ReasoningParser.DetectorMap
    if "qwen4" not in detectors:
        from ._sglang.qwen4_reasoning import Qwen4ReasoningDetector

        detectors["qwen4"] = Qwen4ReasoningDetector


def _tools(module):
    detectors = module.FunctionCallParser.ToolCallParserEnum
    if "qwen4" not in detectors:
        from ._sglang.qwen4_tools import Qwen4Detector

        detectors["qwen4"] = Qwen4Detector


def _chat(module):
    cls = module.OpenAIServingChat
    original = getattr(cls, "_patch_reasoning_skip_special_tokens", None)
    if original is None or getattr(original, "_hcu_qwen4", False):
        return
    if hasattr(module, "is_qwen4_checkpoint"):
        return

    @wraps(original)
    def patch(self, request):
        original(self, request)
        if self.reasoning_parser == "qwen4" or self.tool_call_parser == "qwen4":
            # Both the reasoning boundary and XML delimiters are special ids.
            request.skip_special_tokens = False
        if self.reasoning_parser == "qwen4":
            kwargs = request.chat_template_kwargs or {}
            effort = kwargs.get("reasoning_effort", request.reasoning_effort)
            if effort in ("off", "none"):
                if kwargs.get("enable_thinking") is True:
                    raise ValueError(
                        "enable_thinking=true conflicts with reasoning_effort=off"
                    )
                request.chat_template_kwargs = {**kwargs, "enable_thinking": False}
                request.reasoning_effort = "off"

    patch._hcu_qwen4 = True
    cls._patch_reasoning_skip_special_tokens = patch


def install(_he=None):
    for name, callback in (
        ("parser.template_detection", _detection),
        ("parser.template_manager", _template_manager),
        ("parser.reasoning_parser", _reasoning),
        ("function_call.function_call_parser", _tools),
        ("entrypoints.openai.serving_chat", _chat),
    ):
        post_import.on_module_loaded("sglang.srt." + name, callback)
    registry.register(
        "sglang_qwen4_parsers",
        "qwen4-compat",
        "sglang.srt.parser.template_detection:qwen4",
        registry.MECH_SEAM,
        source=__name__,
    )
