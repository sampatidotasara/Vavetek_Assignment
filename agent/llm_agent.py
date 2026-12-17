"""LLM provider integration and tool-calling navigation agent.

Supported providers (selected by LLM_PROVIDER):
- mock: deterministic offline stub that still drives the agent through the
  same tool-calling protocol (used for offline tests and public runs).
- ollama: local Ollama /api/chat tool calling.
- openai: OpenAI-compatible /chat/completions tool calling (base URL, model
  and API key come from environment variables).

No API keys are stored in code.
"""

import json
import logging
import os
import re
import time
import urllib.error
import urllib.request

from agent.prompts import SYSTEM_PROMPT, TOOL_DESCRIPTIONS
from agent.state import SessionState
from core.planner import make_error_result
from core.planner import plan_routes as default_plan_routes

try:  # python-dotenv is listed in requirements, but keep this optional.
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional dependency fallback
    load_dotenv = None

if load_dotenv is not None:
    try:
        load_dotenv()
    except (OSError, ValueError) as exc:  # pragma: no cover - optional .env fallback
        logging.getLogger(__name__).warning("Could not load .env file: %s", exc)


MAX_TURNS = 16
MAX_TOOL_RETRIES = 3
MAX_LLM_RETRIES = 3


class LLMProviderError(RuntimeError):
    """Raised when an LLM provider request fails."""


def tool_specs():
    """OpenAI-style function/tool schemas exposed to the LLM."""

    return [
        {
            "type": "function",
            "function": {
                "name": "get_session_constraints",
                "description": TOOL_DESCRIPTIONS["get_session_constraints"],
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "switch_case",
                "description": TOOL_DESCRIPTIONS["switch_case"],
                "parameters": {
                    "type": "object",
                    "properties": {
                        "case_reference": {
                            "type": "string",
                            "description": "Case letter/name such as B or case_b.json",
                        },
                        "fields": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Fields to copy, default ['id','obstacles']",
                        },
                    },
                    "required": ["case_reference"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "update_constraints",
                "description": TOOL_DESCRIPTIONS["update_constraints"],
                "parameters": {
                    "type": "object",
                    "properties": {
                        "max_altitude": {"type": "number"},
                        "max_distance": {"type": "number"},
                        "clearance": {"type": "number"},
                        "preference": {
                            "type": "string",
                            "enum": ["shortest", "clearance"],
                        },
                        "start": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 3,
                            "maxItems": 3,
                        },
                        "goal": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 3,
                            "maxItems": 3,
                        },
                        "bounds": {"type": "object"},
                        "obstacles": {"type": "array"},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "add_obstacle",
                "description": TOOL_DESCRIPTIONS["add_obstacle"],
                "parameters": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "min": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 3,
                            "maxItems": 3,
                        },
                        "max": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 3,
                            "maxItems": 3,
                        },
                    },
                    "required": ["id", "min", "max"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "remove_obstacle",
                "description": TOOL_DESCRIPTIONS["remove_obstacle"],
                "parameters": {
                    "type": "object",
                    "properties": {"id": {"type": "string"}},
                    "required": ["id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "plan_routes",
                "description": TOOL_DESCRIPTIONS["plan_routes"],
                "parameters": {
                    "type": "object",
                    "properties": {
                        "request": {
                            "type": "string",
                            "description": "Original user request text",
                        }
                    },
                },
            },
        },
    ]


class BaseLLMProvider:
    name = "base"

    def chat(self, messages, tools):
        raise NotImplementedError


class MockLLMProvider(BaseLLMProvider):
    """Offline deterministic stub implementing the tool-calling protocol."""

    name = "mock"

    @staticmethod
    def _parse_point(text):
        numbers = re.findall(r"-?\d+(?:\.\d+)?", text)
        if len(numbers) != 3:
            return None
        return [float(value) for value in numbers]

    @classmethod
    def _parse_request(cls, request):
        text = request or ""
        lower = text.lower()
        case_action = None
        match = re.search(r"\bcase[_\s\-]*([a-z0-9])\b", lower)
        if match:
            case_action = {
                "case_reference": match.group(1),
                "fields": ["id", "obstacles"],
            }

        updates = {}
        patterns = {
            "max_altitude": [
                r"(?:max(?:imum)?\s+altitude|altitude(?:\s+cap)?)\s*(?:to|of|=|:)?\s*(-?\d+(?:\.\d+)?)",
                r"limit\s+altitude\s+to\s+(-?\d+(?:\.\d+)?)",
            ],
            "max_distance": [
                r"(?:max(?:imum)?(?:\s+travel)?\s+distance|distance\s+limit|limit\s+distance)\s*(?:to|of|=|:)?\s*(-?\d+(?:\.\d+)?)",
            ],
            "clearance": [
                r"(?:minimum\s+)?clearance(?:\s+(?:of|to|=|:))?\s*(-?\d+(?:\.\d+)?)",
            ],
        }
        for key, regexes in patterns.items():
            for pattern in regexes:
                found = re.search(pattern, lower)
                if found:
                    updates[key] = float(found.group(1))
                    break

        if re.search(
            r"\b(greatest|max(?:imum)?|largest|most)\s+clearance\b"
            r"|\bprefer\s+(?:the\s+)?(?:greatest\s+|maximum\s+)?clearance\b"
            r"|\bclearance\s+preference\b",
            lower,
        ):
            updates["preference"] = "clearance"
        elif re.search(r"\bshortest\b|\bprefer\s+shortest\b", lower):
            updates["preference"] = "shortest"

        for field in ("start", "goal"):
            vector = re.search(
                rf"\b{field}\b\s*(?:to|=|:)?\s*[\[\(]\s*([^\]\)]+)[\]\)]",
                lower,
            )
            if vector:
                point = cls._parse_point(vector.group(1))
                if point is not None:
                    updates[field] = point

        add_actions = []
        for found in re.finditer(
            r"\badd\s+obstacle\s+([a-z0-9_\-]+)\s+(?:from\s+)?[\[\(]\s*([^\]\)]+)[\]\)]\s*(?:to|->)\s*[\[\(]\s*([^\]\)]+)[\]\)]",
            lower,
        ):
            p_min = cls._parse_point(found.group(2))
            p_max = cls._parse_point(found.group(3))
            if p_min is not None and p_max is not None:
                add_actions.append(
                    {"id": found.group(1), "min": p_min, "max": p_max}
                )
        remove_actions = [
            found.group(1)
            for found in re.finditer(r"\bremove\s+obstacle\s+([a-z0-9_\-]+)", lower)
        ]
        return case_action, updates, add_actions, remove_actions

    @staticmethod
    def _called(messages, tool_name, arguments=None):
        for message in messages:
            if message.get("role") != "assistant":
                continue
            for call in message.get("tool_calls", []) or []:
                if call.get("name") != tool_name:
                    continue
                if arguments is None:
                    return True
                if call.get("arguments") == arguments:
                    return True
        return False

    @staticmethod
    def _last_tool_result(messages, tool_name):
        for message in reversed(messages):
            if message.get("role") == "tool" and message.get("name") == tool_name:
                try:
                    return json.loads(message.get("content", "{}"))
                except (json.JSONDecodeError, TypeError):
                    return {"ok": False, "error": message.get("content", "")}
        return None

    def chat(self, messages, tools):
        user_request = ""
        for message in messages:
            if message.get("role") == "user":
                user_request = message.get("content", "")
        case_action, updates, add_actions, remove_actions = self._parse_request(user_request)

        if case_action and not self._called(messages, "switch_case"):
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"call_{int(time.time() * 1000)}",
                        "name": "switch_case",
                        "arguments": case_action,
                    }
                ],
            }

        if updates and not self._called(messages, "update_constraints"):
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"call_{int(time.time() * 1000)}",
                        "name": "update_constraints",
                        "arguments": updates,
                    }
                ],
            }

        for action in add_actions:
            if not self._called(messages, "add_obstacle", action):
                return {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"call_{int(time.time() * 1000)}",
                            "name": "add_obstacle",
                            "arguments": action,
                        }
                    ],
                }
        for obstacle_id in remove_actions:
            args = {"id": obstacle_id}
            if not self._called(messages, "remove_obstacle", args):
                return {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"call_{int(time.time() * 1000)}",
                            "name": "remove_obstacle",
                            "arguments": args,
                        }
                    ],
                }

        plan_result = self._last_tool_result(messages, "plan_routes")
        if plan_result is None or (not plan_result.get("ok")):
            calls = sum(
                1
                for message in messages
                if message.get("role") == "assistant"
                for call in (message.get("tool_calls") or [])
                if call.get("name") == "plan_routes"
            )
            if calls <= MAX_TOOL_RETRIES:
                return {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"call_{int(time.time() * 1000)}",
                            "name": "plan_routes",
                            "arguments": {"request": user_request},
                        }
                    ],
                }
            return {
                "role": "assistant",
                "content": "The planning tool failed after bounded retries.",
                "tool_calls": [],
            }

        result = plan_result.get("result") or {}
        explanation = result.get("explanation", "Planning completed.")
        return {
            "role": "assistant",
            "content": explanation,
            "tool_calls": [],
        }


class OpenAICompatProvider(BaseLLMProvider):
    name = "openai"

    def __init__(self, base_url=None, api_key=None, model=None, timeout=None):
        self.base_url = (
            base_url
            or os.getenv("OPENAI_BASE_URL")
            or os.getenv("LLM_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        self.api_key = api_key if api_key is not None else (
            os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY") or ""
        )
        self.model = model or os.getenv("OPENAI_MODEL") or os.getenv("LLM_MODEL") or "gpt-4o-mini"
        self.timeout = float(
            timeout if timeout is not None else os.getenv("LLM_TIMEOUT_SECONDS", "60")
        )

    @staticmethod
    def _to_openai_messages(messages):
        converted = []
        for message in messages:
            role = message.get("role")
            if role == "assistant" and message.get("tool_calls"):
                converted.append(
                    {
                        "role": "assistant",
                        "content": message.get("content") or None,
                        "tool_calls": [
                            {
                                "id": call.get("id")
                                or f"call_{index}",
                                "type": "function",
                                "function": {
                                    "name": call["name"],
                                    "arguments": json.dumps(call.get("arguments", {})),
                                },
                            }
                            for index, call in enumerate(message["tool_calls"])
                        ],
                    }
                )
            elif role == "tool":
                converted.append(
                    {
                        "role": "tool",
                        "tool_call_id": message.get("tool_call_id", ""),
                        "content": message.get("content", ""),
                    }
                )
            else:
                converted.append(
                    {"role": role, "content": message.get("content", "")}
                )
        return converted

    def chat(self, messages, tools):
        url = f"{self.base_url}/chat/completions"
        body = {
            "model": self.model,
            "messages": self._to_openai_messages(messages),
            "tools": tools,
            "tool_choice": "auto",
            "temperature": 0,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise LLMProviderError(
                f"OpenAI-compatible endpoint returned HTTP {exc.code}: {detail}"
            ) from exc
        except Exception as exc:
            raise LLMProviderError(f"OpenAI-compatible request failed: {exc}") from exc

        try:
            message = payload["choices"][0]["message"]
        except Exception as exc:
            raise LLMProviderError(
                f"Unexpected OpenAI-compatible response shape: {payload}"
            ) from exc

        tool_calls = []
        for index, raw_call in enumerate(message.get("tool_calls") or []):
            function = raw_call.get("function", {})
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments) if arguments.strip() else {}
                except json.JSONDecodeError:
                    arguments = {"_raw": arguments}
            tool_calls.append(
                {
                    "id": raw_call.get("id") or f"call_{index}",
                    "name": function.get("name", ""),
                    "arguments": arguments or {},
                }
            )
        return {
            "role": "assistant",
            "content": message.get("content") or "",
            "tool_calls": tool_calls,
        }


class OllamaProvider(BaseLLMProvider):
    name = "ollama"

    def __init__(self, base_url=None, model=None, timeout=None):
        self.base_url = (
            base_url
            or os.getenv("OLLAMA_BASE_URL")
            or os.getenv("LLM_BASE_URL")
            or "http://localhost:11434"
        ).rstrip("/")
        self.model = model or os.getenv("OLLAMA_MODEL") or os.getenv("LLM_MODEL") or "llama3.1"
        self.timeout = float(
            timeout if timeout is not None else os.getenv("LLM_TIMEOUT_SECONDS", "60")
        )

    @staticmethod
    def _to_ollama_messages(messages):
        converted = []
        for message in messages:
            role = message.get("role")
            if role == "assistant" and message.get("tool_calls"):
                converted.append(
                    {
                        "role": "assistant",
                        "content": message.get("content") or "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": call["name"],
                                    "arguments": call.get("arguments", {}),
                                }
                            }
                            for call in message["tool_calls"]
                        ],
                    }
                )
            elif role == "tool":
                converted.append(
                    {
                        "role": "tool",
                        "content": message.get("content", ""),
                        "tool_name": message.get("name", ""),
                    }
                )
            else:
                converted.append(
                    {"role": role, "content": message.get("content", "")}
                )
        return converted

    def chat(self, messages, tools):
        url = f"{self.base_url}/api/chat"
        body = {
            "model": self.model,
            "messages": self._to_ollama_messages(messages),
            "tools": tools,
            "stream": False,
        }
        request = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise LLMProviderError(
                f"Ollama endpoint returned HTTP {exc.code}: {detail}"
            ) from exc
        except Exception as exc:
            raise LLMProviderError(f"Ollama request failed: {exc}") from exc

        message = payload.get("message")
        if not isinstance(message, dict):
            raise LLMProviderError(f"Unexpected Ollama response shape: {payload}")
        tool_calls = []
        for index, raw_call in enumerate(message.get("tool_calls") or []):
            function = raw_call.get("function", {})
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments) if arguments.strip() else {}
                except json.JSONDecodeError:
                    arguments = {"_raw": arguments}
            tool_calls.append(
                {
                    "id": raw_call.get("id") or f"call_{index}",
                    "name": function.get("name", ""),
                    "arguments": arguments or {},
                }
            )
        return {
            "role": "assistant",
            "content": message.get("content") or "",
            "tool_calls": tool_calls,
        }


def get_llm_config(provider=None):
    selected = (
        provider
        or os.getenv("LLM_PROVIDER")
        or "mock"
    ).strip().lower()
    return {"provider": selected}


def create_llm_provider(provider=None, **kwargs):
    """Create a provider from LLM_PROVIDER (or explicit provider argument)."""

    selected = (provider or os.getenv("LLM_PROVIDER") or "mock").strip().lower()
    if selected in ("mock", "stub", "offline"):
        return MockLLMProvider()
    if selected in ("ollama",):
        return OllamaProvider(**kwargs)
    if selected in ("openai", "openai-compatible", "openai_compatible", "compatible"):
        return OpenAICompatProvider(**kwargs)
    raise ValueError(f"Unsupported LLM_PROVIDER: {selected}")


class NavigationAgent:
    """Tool-calling agent driven by an LLM provider."""

    def __init__(
        self,
        state,
        llm_provider=None,
        logger=None,
        planner_func=None,
        generator_func=None,
        tool_retries=MAX_TOOL_RETRIES,
        llm_retries=MAX_LLM_RETRIES,
    ):
        if not isinstance(state, SessionState):
            raise TypeError("state must be a SessionState")
        self.state = state
        self.llm = llm_provider or create_llm_provider()
        self.logger = logger
        self.planner_func = planner_func or default_plan_routes
        self.generator_func = generator_func
        self.tool_retries = max(0, int(tool_retries))
        self.llm_retries = max(0, int(llm_retries))
        self.last_plan_result = None

    def _log(self, event, **fields):
        if self.logger is None:
            return
        payload = {"event": event}
        payload.update(fields)
        try:
            self.logger(payload)
        except Exception as exc:  # noqa: BLE001 - logger callback is an external boundary
            logging.getLogger(__name__).warning("Logger callback failed: %s", exc)

    def _constraint_summary(self):
        scene = self.state.scene
        return {
            "scene_id": scene["id"],
            "bounds": scene["bounds"],
            "start": scene["start"],
            "goal": scene["goal"],
            "max_altitude": scene["max_altitude"],
            "max_distance": scene["max_distance"],
            "clearance": scene["clearance"],
            "obstacles": scene["obstacles"],
            "preference": scene["preference"],
        }

    def _execute_tool(self, name, arguments, current_request):
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise TypeError("Tool arguments must be a JSON object")
        if name == "get_session_constraints":
            return self._constraint_summary()
        if name == "switch_case":
            reference = arguments.get("case_reference")
            if not reference:
                raise ValueError("case_reference is required")
            fields = arguments.get("fields")
            if fields is not None and not isinstance(fields, list):
                raise ValueError("fields must be a list")
            self.state.resolve_case(reference, fields=fields)
            return self._constraint_summary()
        if name == "update_constraints":
            allowed = {
                "max_altitude", "max_distance", "clearance", "preference",
                "start", "goal", "bounds", "obstacles",
            }
            unknown = sorted(set(arguments) - allowed)
            if unknown:
                raise ValueError(f"Unknown constraint field(s): {', '.join(unknown)}")
            updates = {
                key: value
                for key, value in arguments.items()
                if value is not None
            }
            self.state.update_constraints(updates)
            return self._constraint_summary()
        if name == "add_obstacle":
            obstacle = {
                "id": arguments["id"],
                "min": arguments["min"],
                "max": arguments["max"],
            }
            self.state.add_obstacle(obstacle)
            return self._constraint_summary()
        if name == "remove_obstacle":
            self.state.remove_obstacle(arguments["id"])
            return self._constraint_summary()
        if name == "plan_routes":
            request = arguments.get("request")
            if request is None or request == "":
                request = current_request
            if not isinstance(request, str):
                raise TypeError("request must be a string")
            kwargs = {"request": request, "logger": self.logger}
            if self.generator_func is not None:
                kwargs["generator_func"] = self.generator_func
            result = self.planner_func(self.state.scene, **kwargs)
            self.last_plan_result = result
            return result
        raise ValueError(f"Unknown tool: {name}")

    def _call_llm(self, messages):
        last_error = None
        for attempt in range(self.llm_retries + 1):
            try:
                self._log(
                    "llm_call",
                    provider=getattr(self.llm, "name", type(self.llm).__name__),
                    attempt=attempt + 1,
                    turns=len(messages),
                )
                return self.llm.chat(messages, tools=tool_specs())
            except Exception as exc:  # noqa: BLE001 - LLM provider boundary, logged and bounded
                last_error = exc
                self._log(
                    "llm_failure",
                    attempt=attempt + 1,
                    error=str(exc),
                )
                if attempt < self.llm_retries:
                    time.sleep(0.1 * (attempt + 1))
        raise LLMProviderError(str(last_error))

    def run(self, request):
        """Interpret a request through tool calls and return a schema result."""

        self.last_plan_result = None
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": request},
        ]
        started_tool_calls = 0

        try:
            for _turn in range(MAX_TURNS):
                try:
                    assistant = self._call_llm(messages)
                except LLMProviderError as exc:
                    result = make_error_result(
                        self.state.scene,
                        request,
                        "LLM_FAILURE",
                        f"LLM provider failed after bounded retries: {exc}",
                    )
                    self.state.record_result(request, result)
                    self._log("decision", status="error", reason=str(exc))
                    return result

                normalized_calls = []
                for index, call in enumerate(assistant.get("tool_calls") or []):
                    normalized_calls.append(
                        {
                            "id": call.get("id") or f"call_{_turn}_{index}",
                            "name": call.get("name", ""),
                            "arguments": call.get("arguments") or {},
                        }
                    )
                messages.append(
                    {
                        "role": "assistant",
                        "content": assistant.get("content") or "",
                        "tool_calls": normalized_calls,
                    }
                )

                if not normalized_calls:
                    break

                for call in normalized_calls:
                    started_tool_calls += 1
                    name = call["name"]
                    arguments = call["arguments"]
                    self._log(
                        "tool_call",
                        tool=name,
                        arguments=arguments,
                        started_count=len(messages),
                    )
                    tool_result = None
                    tool_error = None
                    for retry in range(self.tool_retries + 1):
                        try:
                            tool_result = self._execute_tool(name, arguments, request)
                            tool_error = None
                            break
                        except (
                            ValueError,
                            TypeError,
                            KeyError,
                            FileNotFoundError,
                        ) as exc:
                            # Invalid arguments are not transient; do not retry
                            # identical bad arguments.
                            message = f"Invalid arguments for tool {name}: {exc}"
                            self._log(
                                "tool_result",
                                tool=name,
                                ok=False,
                                error=message,
                            )
                            result = make_error_result(
                                self.state.scene,
                                request,
                                "MALFORMED_INPUT",
                                message,
                            )
                            self.state.record_result(request, result)
                            self._log(
                                "decision",
                                status="error",
                                reason=message,
                            )
                            return result
                        except Exception as exc:  # noqa: BLE001 - tool boundary, logged and bounded
                            tool_error = str(exc)
                            self._log(
                                "tool_failure",
                                tool=name,
                                retry=retry + 1,
                                error=tool_error,
                            )
                    if tool_error is None:
                        content = {"ok": True, "result": tool_result}
                    else:
                        self._log(
                            "tool_result",
                            tool=name,
                            ok=False,
                            error=tool_error,
                        )
                        result = make_error_result(
                            self.state.scene,
                            request,
                            "TOOL_FAILURE",
                            f"Tool {name} failed after bounded retries: {tool_error}",
                        )
                        self.state.record_result(request, result)
                        self._log(
                            "decision",
                            status="error",
                            reason=tool_error,
                        )
                        return result
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "name": name,
                            "content": json.dumps(content, ensure_ascii=False),
                        }
                    )
                    self._log(
                        "tool_result",
                        tool=name,
                        ok=True,
                        error=None,
                    )
        except Exception as exc:  # defensive agent boundary; never crash CLI
            logging.getLogger(__name__).exception("Agent execution failed")
            result = make_error_result(
                self.state.scene,
                request,
                "TOOL_FAILURE",
                f"Agent execution failed: {exc}",
            )
            self.state.record_result(request, result)
            return result

        if self.last_plan_result is None:
            result = make_error_result(
                self.state.scene,
                request,
                "LLM_FAILURE",
                "LLM did not produce a deterministic plan_routes tool result.",
            )
            self.state.record_result(request, result)
            self._log("decision", status="error", reason="plan_routes not called")
            return result

        result = self.last_plan_result
        self.state.record_result(request, result)
        self._log(
            "decision",
            status=result.get("status"),
            attempts=result.get("attempts"),
            recommended=result.get("recommended_route_id"),
        )
        return result


def run_agent(state, request, llm_provider=None, logger=None, **kwargs):
    """Convenience function used by run.py and tests."""

    agent = NavigationAgent(
        state=state,
        llm_provider=llm_provider,
        logger=logger,
        **kwargs,
    )
    return agent.run(request)
