"""Customer-configured tools for Calley agents.

An agent owner sets tools up in the console; each one is a :class:`ToolConfig`
stored on the session. :class:`ToolRuntime` turns them into LLM function schemas
for a call and runs them, with the same rules for every tool:

- The result the LLM sees is an instruction on what to tell the caller, built
  from the tool's result template, so the agent says what actually happened.
- A failure or timeout returns the tool's failure message instead of silence.
- Repeating a call with the same arguments returns the first result, so a send
  or a booking never happens twice in one call.
- ``max_uses_per_call`` caps how often a tool runs in a call.
- Every run is logged on the session with its arguments, outcome and latency.

The console's "Test tool" button runs the same code, either as a dry run that
shows the request it would make or for real.
"""

import asyncio
import json
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any, Literal
from xml.sax.saxutils import escape

import httpx
from loguru import logger
from pydantic import BaseModel, Field, field_validator

from calley.config import CalleySettings
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.frames.frames import EndFrame, TTSSpeakFrame
from pipecat.services.llm_service import FunctionCallParams

ToolType = Literal[
    "end_call", "record_follow_up", "schedule_callback", "transfer_call", "send_message", "http"
]

_PLACEHOLDER = re.compile(r"\{([a-zA-Z_][\w.:-]*)\}")
_RESPONSE_CHARS = 1500


DEFAULT_FAILURE_NOTE = (
    "That didn't work. Tell the caller you couldn't do it right now and offer to "
    "have the team follow up. Don't say it was done."
)


class ToolParam(BaseModel):
    """One parameter the LLM fills when it calls a tool."""

    name: str
    type: Literal["string", "number", "boolean"] = "string"
    description: str = ""
    required: bool = True
    options: list[str] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def _identifier(cls, value: str) -> str:
        if not re.fullmatch(r"[a-zA-Z_]\w{0,40}", value):
            raise ValueError("parameter names use letters, digits and _ only")
        return value


class ToolConfig(BaseModel):
    """A tool as the agent owner configured it."""

    id: str = ""
    name: str
    type: ToolType
    enabled: bool = True
    description: str = ""
    params: list[ToolParam] = Field(default_factory=list)
    needs_confirmation: bool = False
    pre_message: str = ""
    result_template: str = ""
    failure_message: str = ""
    timeout_secs: float = Field(default=8.0, ge=1, le=30)
    max_uses_per_call: int = Field(default=0, ge=0)
    mock: bool = False
    mock_result: str = ""
    # send_message
    channel: Literal["sms", "whatsapp"] = "sms"
    message_template: str = ""
    # transfer_call
    transfer_number: str = ""
    # http
    http_method: Literal["GET", "POST", "PUT", "PATCH", "DELETE"] = "POST"
    http_url: str = ""
    http_headers: str = ""
    http_body: str = ""

    @field_validator("name")
    @classmethod
    def _tool_name(cls, value: str) -> str:
        if not re.fullmatch(r"[a-zA-Z_][\w-]{0,63}", value):
            raise ValueError("tool names use letters, digits, _ and - only, up to 64 characters")
        return value


def default_tools() -> list[dict]:
    """The tools a new agent starts with."""
    tools = [
        ToolConfig(
            id="end_call",
            name="end_call",
            type="end_call",
            description="The caller said goodbye, or the conversation is complete.",
            params=[
                ToolParam(
                    name="goodbye_message",
                    description="A short goodbye to say, if you haven't said one yet.",
                    required=False,
                )
            ],
        ),
        ToolConfig(
            id="record_follow_up",
            name="record_follow_up",
            type="record_follow_up",
            description=(
                "Note something the team must do after the call: a demo, information to "
                "send, a problem to look into, a question to confirm."
            ),
            params=[
                ToolParam(name="request", description="What the team should do."),
                ToolParam(
                    name="details",
                    description="Time, topic or the caller's words.",
                    required=False,
                ),
            ],
            needs_confirmation=True,
            result_template="Tell the caller it is noted and the team will follow up.",
        ),
        ToolConfig(
            id="schedule_callback",
            name="schedule_callback",
            type="schedule_callback",
            description="The caller wants to be called back at a particular time.",
            params=[
                ToolParam(
                    name="preferred_time",
                    description="Day and time the caller agreed to, e.g. 'कल शाम 5 बजे'.",
                )
            ],
            needs_confirmation=True,
            result_template="Confirm the callback time {preferred_time} in a few words.",
        ),
        ToolConfig(
            id="transfer_call",
            name="transfer_call",
            type="transfer_call",
            enabled=False,
            description="The caller asks for a person, or you can't help with their request.",
            params=[ToolParam(name="reason", description="Why the caller needs a person.")],
            pre_message="एक second, मैं आपको हमारी team से connect कर रहा हूँ।",
            failure_message=(
                "Transfer didn't go through. Apologise, and offer a callback from the team."
            ),
        ),
    ]
    return [tool.model_dump() for tool in tools]


def parse_tools(raw: list[dict] | None) -> list[ToolConfig]:
    """Validate stored tool dicts; raises ``ValueError`` on duplicates or bad config."""
    tools = [ToolConfig(**item) for item in (raw if raw is not None else default_tools())]
    names = [tool.name for tool in tools if tool.enabled]
    duplicates = {name for name in names if names.count(name) > 1}
    if duplicates:
        raise ValueError(f"Two enabled tools share a name: {', '.join(sorted(duplicates))}")
    return tools


def render(template: str, values: dict[str, Any], *, strict: bool = False) -> str:
    """Fill ``{name}`` placeholders; ``{a.b}`` walks into nested values.

    Args:
        template: Text with placeholders.
        values: Values by name.
        strict: Raise ``KeyError`` for a placeholder with no value instead of
            leaving it as written.
    """

    def lookup(key: str) -> Any:
        if key in values:
            return values[key]
        current: Any = values
        for part in key.split("."):
            if isinstance(current, dict) and part in current:
                current = current[part]
            else:
                raise KeyError(key)
        return current

    def substitute(match: re.Match) -> str:
        try:
            value = lookup(match.group(1))
        except KeyError:
            if strict:
                raise
            return match.group(0)
        return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)

    return _PLACEHOLDER.sub(substitute, template)


def _render_json(node: Any, values: dict[str, Any]) -> Any:
    """Render placeholders in every string of a JSON value; a lone placeholder keeps its type."""
    if isinstance(node, dict):
        return {key: _render_json(value, values) for key, value in node.items()}
    if isinstance(node, list):
        return [_render_json(value, values) for value in node]
    if isinstance(node, str):
        whole = _PLACEHOLDER.fullmatch(node)
        if whole and whole.group(1) in values:
            return values[whole.group(1)]
        return render(node, values, strict=True)
    return node


class ToolError(Exception):
    """A tool could not do its job; the message is for the logs and the console."""


class ToolRuntime:
    """Runs one session's tools during a call, or from the console's test button."""

    def __init__(
        self,
        *,
        session: Any,
        settings: CalleySettings,
        on_captured: Callable[[], Awaitable[None]] | None = None,
    ):
        """Initialize the runtime.

        Args:
            session: The ``AgentSession`` whose tools, variables and links to use.
            settings: Credentials for telephony and messaging.
            on_captured: Called after the session's captured details or tool log change.
        """
        self._session = session
        self._settings = settings
        self._on_captured = on_captured
        self._tools = {tool.name: tool for tool in parse_tools(session.tools) if tool.enabled}
        self._results: dict[str, dict] = {}
        self._uses: dict[str, int] = {}

    # Values templates can use

    def template_values(self, args: dict[str, Any] | None = None) -> dict[str, Any]:
        """Arguments, input variables, links and call details, by placeholder name."""
        session = self._session
        values: dict[str, Any] = {
            "customer_name": session.customer_name,
            "caller_number": session.phone_number,
            "call_id": session.call_sid or session.session_id,
            "session_id": session.session_id,
        }
        for variable in session.input_variables:
            if variable.get("key"):
                values[variable["key"]] = variable.get("value", "")
        for link in session.links:
            if link.get("name"):
                values[f"link:{link['name']}"] = link.get("url", "")
        values.update(args or {})
        return values

    # LLM schemas

    def schemas(self) -> list[FunctionSchema]:
        """One function schema per enabled tool, with its handler attached."""
        return [self._schema(tool) for tool in self._tools.values()]

    def _schema(self, tool: ToolConfig) -> FunctionSchema:
        properties: dict[str, Any] = {}
        for param in tool.params:
            prop: dict[str, Any] = {"type": param.type, "description": param.description}
            if param.options:
                prop["enum"] = param.options
            properties[param.name] = prop
        description = tool.description.strip() or tool.name
        if tool.needs_confirmation:
            description += (
                " Call it only after the caller clearly agreed, and after reading the details "
                "back to them."
            )

        async def handler(params: FunctionCallParams):
            await params.result_callback(await self.run_live(tool, dict(params.arguments), params))

        return FunctionSchema(
            name=tool.name,
            description=description,
            properties=properties,
            required=[param.name for param in tool.params if param.required],
            handler=handler,
        )

    # Running

    async def run_live(
        self, tool: ToolConfig, args: dict[str, Any], params: FunctionCallParams | None = None
    ) -> dict:
        """Run a tool for the LLM and return what to tell the caller."""
        key = f"{tool.name}:{json.dumps(args, sort_keys=True, ensure_ascii=False)}"
        if key in self._results:
            logger.info(f"[Tool] {tool.name} repeated with the same arguments; reusing result")
            return {
                **self._results[key],
                "note": "Already done earlier in this call. " + self._results[key]["note"],
            }
        uses = self._uses.get(tool.name, 0)
        if tool.max_uses_per_call and uses >= tool.max_uses_per_call:
            return {
                "status": "limit_reached",
                "note": "This was already done the allowed number of times on this call. "
                "Don't offer it again.",
            }
        self._uses[tool.name] = uses + 1

        if tool.pre_message.strip() and params is not None and tool.type != "transfer_call":
            await params.llm.push_frame(TTSSpeakFrame(text=render(tool.pre_message, args)))

        started = time.monotonic()
        try:
            output = await asyncio.wait_for(
                self.execute(tool, args, params=params), timeout=tool.timeout_secs
            )
            status = "ok"
            note = self.result_note(tool, args, output)
        except Exception as exc:
            reason = "timed out" if isinstance(exc, asyncio.TimeoutError) else str(exc)
            logger.warning(f"[Tool] {tool.name} failed: {reason}")
            output = {"error": reason}
            status = "failed"
            note = tool.failure_message.strip() or DEFAULT_FAILURE_NOTE
        latency_ms = int((time.monotonic() - started) * 1000)
        result = {"status": status, "note": note}
        if status == "ok":
            self._results[key] = result
        await self._log(tool, args, status, output, latency_ms)
        return result

    def result_note(self, tool: ToolConfig, args: dict[str, Any], output: dict) -> str:
        """What the agent is told after the tool succeeds."""
        values = {**self.template_values(args), **output}
        if tool.result_template.strip():
            return render(tool.result_template, values)
        if tool.type == "http":
            return (
                "The system replied: "
                + output.get("response_text", "")[:_RESPONSE_CHARS]
                + ". Tell the caller what matters from it in one or two sentences."
            )
        return output.get("note", "Done. Tell the caller in a few words.")

    async def _log(self, tool: ToolConfig, args: dict, status: str, output: dict, ms: int):
        entry = {
            "tool": tool.name,
            "args": args,
            "status": status,
            "output": json.dumps(output, ensure_ascii=False)[:500],
            "latency_ms": ms,
            "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        self._session.tool_log.append(entry)
        if self._on_captured is not None:
            await self._on_captured()

    async def execute(
        self,
        tool: ToolConfig,
        args: dict[str, Any],
        *,
        params: FunctionCallParams | None = None,
        dry_run: bool = False,
    ) -> dict:
        """Do the tool's work and return its output.

        Args:
            tool: The tool to run.
            args: Arguments from the LLM or the test form.
            params: The live function call, when run during a call.
            dry_run: Build and return the request without sending it.

        Raises:
            ToolError: If the tool can't run with this configuration.
        """
        if tool.mock:
            text = render(tool.mock_result or "Done.", self.template_values(args))
            if tool.type != "http":
                return {"note": text}
            try:
                data = json.loads(text)
            except ValueError:
                data = text
            return {"response": data, "response_text": text}
        runner = {
            "end_call": self._end_call,
            "record_follow_up": self._record_follow_up,
            "schedule_callback": self._schedule_callback,
            "transfer_call": self._transfer_call,
            "send_message": self._send_message,
            "http": self._http,
        }[tool.type]
        return await runner(tool, args, params, dry_run)

    # Tool types

    async def _end_call(self, tool, args, params, dry_run):
        if dry_run or params is None:
            return {"note": "The call would end here."}
        goodbye = str(args.get("goodbye_message", "")).strip()
        if goodbye:
            speak = TTSSpeakFrame(text=goodbye)
            speak.interruptible = False
            await params.llm.push_frame(speak)
        await params.llm.push_frame(EndFrame())
        return {"note": "The call is ending. Say nothing more."}

    async def _capture(self, key: str, value: Any):
        self._session.captured_details[key] = value
        if self._on_captured is not None:
            await self._on_captured()

    async def _record_follow_up(self, tool, args, params, dry_run):
        if not dry_run:
            follow_ups = self._session.captured_details.setdefault("follow_ups", [])
            follow_ups.append({k: v for k, v in args.items()})
            await self._capture("follow_ups", follow_ups)
        return {"note": "Noted for the team. Say it is noted and the team will follow up."}

    async def _schedule_callback(self, tool, args, params, dry_run):
        when = str(args.get("preferred_time", "")).strip()
        if not when:
            raise ToolError("preferred_time is empty")
        if not dry_run:
            await self._capture("callback_time", when)
        return {"note": f"Callback noted for {when}. Confirm the time in a few words."}

    async def _transfer_call(self, tool, args, params, dry_run):
        number = tool.transfer_number.strip()
        if not number:
            raise ToolError("No transfer number is set on this tool")
        session = self._session
        if session.telephony_provider != "twilio" or not session.call_sid:
            raise ToolError("Live transfer works on Twilio phone calls only")
        s = self._settings
        if not (s.twilio_account_sid and s.twilio_auth_token):
            raise ToolError("Twilio credentials are missing")
        twiml = f"<Response><Dial>{escape(number)}</Dial></Response>"
        url = (
            f"https://api.twilio.com/2010-04-01/Accounts/{s.twilio_account_sid}"
            f"/Calls/{session.call_sid}.json"
        )
        if dry_run:
            return {"request": {"method": "POST", "url": url, "Twiml": twiml}}
        if params is not None and tool.pre_message.strip():
            speak = TTSSpeakFrame(text=render(tool.pre_message, args))
            speak.interruptible = False
            await params.llm.push_frame(speak)
            # Twilio replaces the call's audio as soon as it gets the new TwiML, so the
            # line has to be heard first.
            await asyncio.sleep(1.0 + 0.07 * len(tool.pre_message))
        async with httpx.AsyncClient(
            auth=(s.twilio_account_sid, s.twilio_auth_token), timeout=10.0
        ) as client:
            resp = await client.post(url, data={"Twiml": twiml})
        if resp.status_code >= 400:
            raise ToolError(f"Twilio transfer failed ({resp.status_code}): {resp.text[:200]}")
        await self._capture("transferred_to", number)
        return {"note": "The call is being transferred. Say nothing more."}

    async def _send_message(self, tool, args, params, dry_run):
        if not tool.message_template.strip():
            raise ToolError("The message template is empty")
        try:
            body = render(tool.message_template, self.template_values(args), strict=True)
        except KeyError as exc:
            raise ToolError(f"The message uses {{{exc.args[0]}}}, which has no value") from exc
        to = self._session.phone_number.strip()
        s = self._settings
        problems = []
        if not to:
            problems.append("This call has no phone number to message")
        if tool.channel == "whatsapp":
            if not s.twilio_whatsapp_from:
                problems.append("TWILIO_WHATSAPP_FROM is not set")
            sender, to = f"whatsapp:{s.twilio_whatsapp_from}", f"whatsapp:{to}"
        else:
            sender = s.twilio_from_number
        if not (s.twilio_account_sid and s.twilio_auth_token and sender):
            problems.append("Twilio messaging credentials are missing")
        url = f"https://api.twilio.com/2010-04-01/Accounts/{s.twilio_account_sid}/Messages.json"
        request = {"From": sender, "To": to, "Body": body}
        if dry_run:
            return {"request": request, "problems": problems}
        if problems:
            raise ToolError(problems[0])
        async with httpx.AsyncClient(
            auth=(s.twilio_account_sid, s.twilio_auth_token), timeout=10.0
        ) as client:
            resp = await client.post(url, data=request)
        if resp.status_code >= 400:
            raise ToolError(f"Message failed ({resp.status_code}): {resp.text[:200]}")
        sent = self._session.captured_details.setdefault("messages_sent", [])
        sent.append({"channel": tool.channel, "body": body})
        await self._capture("messages_sent", sent)
        return {"note": f"The {tool.channel} message was sent. Tell the caller it's on its way."}

    async def _http(self, tool, args, params, dry_run):
        if not tool.http_url.strip():
            raise ToolError("The API URL is empty")
        values = self.template_values(args)
        try:
            url = render(tool.http_url, values, strict=True)
            headers = (
                _render_json(json.loads(tool.http_headers), values)
                if tool.http_headers.strip()
                else {}
            )
            body = (
                _render_json(json.loads(tool.http_body), values) if tool.http_body.strip() else None
            )
        except KeyError as exc:
            raise ToolError(f"The request uses {{{exc.args[0]}}}, which has no value") from exc
        except json.JSONDecodeError as exc:
            raise ToolError(f"Headers or body are not valid JSON: {exc}") from exc
        if not isinstance(headers, dict):
            raise ToolError("Headers must be a JSON object")
        request = {"method": tool.http_method, "url": url, "headers": headers, "body": body}
        if dry_run:
            return {"request": request}
        async with httpx.AsyncClient(timeout=tool.timeout_secs) as client:
            kwargs: dict[str, Any] = {"headers": {k: str(v) for k, v in headers.items()}}
            if body is not None and tool.http_method != "GET":
                kwargs["json"] = body
            elif body is not None and isinstance(body, dict):
                kwargs["params"] = body
            resp = await client.request(tool.http_method, url, **kwargs)
        if resp.status_code >= 400:
            raise ToolError(f"API returned {resp.status_code}: {resp.text[:200]}")
        text = resp.text[:_RESPONSE_CHARS]
        try:
            data = resp.json()
        except ValueError:
            data = None
        await self._capture(f"{tool.name}_response", data if data is not None else text)
        return {"response": data if data is not None else text, "response_text": text}
