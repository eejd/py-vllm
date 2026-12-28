# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.parser.engine.registered_adapters import InklingParserToolAdapter


class InklingEngineToolParser(InklingParserToolAdapter):  # type: ignore[valid-type, misc]
    # The structural tag is registered in structural_tag_registry.py. Without
    # it, named and required tool choice fall back to "auto".
    #
    # supports_required_and_named stays explicit. When
    # VLLM_ENFORCE_STRICT_TOOL_CALLING is off, __init_subclass__ does not force it
    # and get_structural_tag returns None, so the base default (True) would route
    # required and named choice through the JSON-list parser.
    structural_tag_model = "inkling"
    supports_required_and_named = False
