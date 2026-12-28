# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.parser.engine.registered_adapters import InklingParserToolAdapter


class InklingEngineToolParser(InklingParserToolAdapter):  # type: ignore[valid-type, misc]
    # Required and named tool choices are enforced by the grammar that
    # InklingParser.adjust_request builds for Inkling2, so the output is a
    # tool call that this parser reads natively. No structural tag is used.
    structural_tag_model = None
    supports_required_and_named = False
