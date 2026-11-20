"""Synchronous provider calls; callbacks persist every attempt before retrying."""

from datetime import datetime, timezone
import json
import time

import anthropic
import openai


def request_parameters(provider, model, system, user, schema, temperature, max_output_tokens=512, decision_id=None):
    if provider == "openai":
        return dict(model=model, instructions=system, input=user, temperature=temperature,
            reasoning={"effort": "none"}, max_output_tokens=max_output_tokens, store=False,
            text={"format": {"type": "json_schema", "name": "decision", "strict": True, "schema": schema}},
            metadata={"decision_id": decision_id} if decision_id else {})
    if provider != "anthropic":
        raise ValueError("Provider must be openai or anthropic")
    params = dict(model=model, system=system, messages=[{"role": "user", "content": user}],
                  max_tokens=max_output_tokens, metadata={"user_id": decision_id} if decision_id else {})
    if model in ("claude-sonnet-5-5", "claude-haiku-5-5"):
        if temperature is not None:
            raise ValueError("Claude 5.5 uses provider-controlled temperature; omit temperature")
        params.update(output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}})
        if model == "claude-sonnet-5-5":
            params["thinking"] = {"type": "between_tools"}
        # Haiku rejected between_tools in the smoke test; omit thinking as pre-declared.
    else:
        params.update(temperature=temperature, thinking={"type": "disabled"},
            tools=[{"name": "decision", "description": "Return the decision.", "input_schema": schema}],
            tool_choice={"type": "tool", "name": "decision", "disable_parallel_tool_use": True})
    return params


def parse_output(response, provider, schema):
    if provider == "openai":
        if response.status != "completed":
            raise ValueError("Response did not complete")
        parsed = json.loads(response.output_text)
    elif any(block.type == "tool_use" for block in response.content):
        blocks = [block for block in response.content if block.type == "tool_use" and block.name == "decision"]
        if response.stop_reason != "tool_use" or len(blocks) != 1:
            raise ValueError("Expected one complete decision tool call")
        parsed = blocks[0].input
    else:
        if response.stop_reason != "end_turn":
            raise ValueError("Response did not complete")
        parsed = json.loads("".join(block.text for block in response.content if block.type == "text"))
    if not isinstance(parsed, dict) or set(parsed) != set(schema["required"]):
        raise ValueError("Output fields differ from schema")
    for key, spec in schema["properties"].items():
        if not isinstance(parsed[key], str) or ("enum" in spec and parsed[key] not in spec["enum"]):
            raise ValueError("Output values differ from schema")
    # Word limits are prompt instructions, not grounds for excluding a response.
    return parsed


def call(provider, model, system, user, schema, temperature, *, max_output_tokens=512,
         decision_id=None, on_request=None, on_attempt=None):
    params = request_parameters(provider, model, system, user, schema, temperature, max_output_tokens, decision_id)
    if on_request:
        on_request(params)
    # SDK retries are disabled so no provider attempt escapes our log callback.
    client = openai.OpenAI(max_retries=0, timeout=60) if provider == "openai" else anthropic.Anthropic(max_retries=0, timeout=60)
    try:
        api_retries = truncation_retries = 0
        # Separate budgets: three transient API retries and two max_tokens retries.
        for attempt in range(6):
            result = dict(parsed=None, raw=None, input_tokens=None, output_tokens=None, latency_ms=None,
                error=None, error_type=None, returned_model=None, fatal=False, attempt_idx=attempt,
                timestamp_utc=datetime.now(timezone.utc).isoformat())
            started = time.perf_counter()
            retryable = False
            try:
                response = client.responses.create(**params) if provider == "openai" else client.messages.create(**params)
                result.update(raw=response.model_dump(mode="json"), returned_model=response.model,
                    input_tokens=response.usage.input_tokens if response.usage else None,
                    output_tokens=response.usage.output_tokens if response.usage else None)
                result["parsed"] = parse_output(response, provider, schema)
            except (openai.APIError, anthropic.APIError) as exc:
                message = str(exc)
                status = getattr(exc, "status_code", None)
                temperature_error = "temperature" in message.lower()
                retryable = isinstance(exc, (openai.APITimeoutError, anthropic.APITimeoutError)) or status == 429 or (
                    isinstance(status, int) and 500 <= status < 600)
                retryable = retryable and api_retries < 3
                if retryable:
                    api_retries += 1
                result.update(error=(("Provider rejected temperature; it was not dropped: " if temperature_error else "") + message)[:300],
                              error_type="api", fatal=temperature_error)
                result["raw"] = {"error_class": type(exc).__name__, "status_code": getattr(exc, "status_code", None)}
            except (ValueError, TypeError, AttributeError):
                result.update(error="Response failed schema or completion validation", error_type="parse")
                if (result["raw"] or {}).get("stop_reason") == "max_tokens" and truncation_retries < 2:
                    truncation_retries += 1
                    retryable = True
            result["latency_ms"] = (time.perf_counter() - started) * 1000
            if on_attempt:
                on_attempt(result)
            if not retryable or result["fatal"] or attempt == 5:
                return result
            time.sleep(2**min(attempt, 2))
    finally:
        client.close()
