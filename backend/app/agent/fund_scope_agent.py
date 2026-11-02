"""基金范围确认 Agent。

该节点只负责确认当前问题涉及的基金集合，不负责检索年报或市场数据。
"""
import json
import logging
import re
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationError

from app.agent.multi_agent_state import MultiAgentState
from app.core.deepseek_llm import create_chat_llm
from app.core.llm_concurrency import llm_ainvoke
from app.tools.conversation_utils import request_history_for_prompt
from app.tools.llm_json import extract_json_block
from app.services.router import RouteResult, ScopeBasis, _parse_route

logger = logging.getLogger(__name__)
FUND_CODE_RE = re.compile(r"(?<!\d)\d{6}(?!\d)")
MAX_FUND_SCOPE_TOOL_ROUNDS = 4
MAX_FUND_SCOPE_JSON_RETRIES = 2


class FundTarget(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    fund_name: str = ""
    fund_code: str = Field(pattern=r"^\d{6}$")
    confidence: float | None = None


class FundScope(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    query: str = ""
    resolved_query: str = Field(default="", max_length=8000)
    scope_basis: list[ScopeBasis] = Field(default_factory=list, max_length=50)
    funds: list[FundTarget] = Field(default_factory=list)
    total_count: int = 0
    coverage_status: Literal["confirmed", "candidate", "incomplete"] = "candidate"
    missing_or_uncertain: list[str] = Field(default_factory=list)
    needs_clarification: StrictBool = False


FUND_SCOPE_SYSTEM_PROMPT = """你是基金范围确认 Agent。你的唯一职责是确认用户问题涉及哪些基金。

工作规则：
1. 明确点名的基金必须逐只确认。
2. 用户给出 6 位代码时可直接使用，但不得修改代码；可使用 rag_match_fund_codes 确认基金是否存在或者基金代码对应的基金名称。
3. 用户给出的基金名称时，调用 rag_identify_funds 工具确认基金是否存在或者基金名称对应的基金代码。
4. 有关基金板块、主题问题，调用 rag_identify_funds 查询候选基金，必要时提高 top_k，因为有关基金的数量可能会大于 top_k。
5. 只能把工具返回或用户明确给出的基金写入 funds。无法确认的名称写入 missing_or_uncertain。
6. 最终只输出 JSON，不要 Markdown。query 由系统保留，另外输出 resolved_query、scope_basis、needs_clarification。
7. funds 输出 requested_name、fund_name、fund_code 和 confidence。
8. ROUTE_SCOPE_BASIS 是分类器提取的范围线索，不是基金名称匹配的确认结果。以当前问题为准，仅解析其中实际引用的范围。
9. 板块加规模、费率或持仓条件时，先确认板块候选基金；条件由后续 Agent 检索，不在本节点筛选。
10. 名称有多个无法区分的匹配，或明确点名的基金有未确认项时，needs_clarification=true，不可擅自挑选或忽略。
    板块候选集合覆盖不全仅标记 candidate/incomplete，不因 top_k 限制自动请求用户澄清。
11. 工具报错不是名称不存在或歧义，不得据此请求用户澄清。
12. 在本次范围确认中一并理解当前问题和历史，不另行调用分类器：
    resolved_query 仅补全当前问题的省略和指代，保留全部条件、否定、比较对象和时间。
    当前问题优先，新话题不继承旧对象或条件。只有明确追问才继承对应对象，不合并所有历史基金。
    上一轮在请求补充对象时，用户仅回复代码或名称，应补全上一轮待回答的问题。
13. scope_basis 逐项摘录当前问题或被实际引用历史中的基金代码、基金名称或板块，
    kind 为 fund_code/fund_name/sector，source 为 current/history，value 必须是原文连续文字。
    线索不等于已确认基金，不得把股票代码当基金代码、把公司名称当板块。
    resolved_query 不得引入原文和所选依据以外的代码；名称对应的确认代码写入 funds。
14. 缺少查询对象或指代有歧义时，needs_clarification=true，不猜测；无需调用工具猜对象。
    无法补全时 resolved_query 保留当前原文，scope_basis 可为空。

JSON 输出示例：
{
  "resolved_query": "159103的持仓",
  "scope_basis": [{"kind":"fund_code","value":"159103","source":"current"}],
  "funds": [
    {"requested_name": "用户需要的基金名称", "fund_name": "工具确认的基金名称", "fund_code": "159xxx", "confidence": 0.95}
  ],
  "total_count": 4,
  "coverage_status": "confirmed|candidate|incomplete",
  "missing_or_uncertain": [],
  "needs_clarification": false
}
"""


def _get_scope_tools() -> list:
    from app.agent.retrieval_agent import _get_tools_for_agent

    return [
        tool
        for tool in _get_tools_for_agent("rag_agent")
        if tool.name in {"rag_identify_funds", "rag_match_fund_codes"}
    ]


def _latest_user_query(state: MultiAgentState) -> str:
    for message in reversed(state.get("messages", [])):
        if isinstance(message, HumanMessage):
            return str(message.content)
    return ""


def _codes_from_text(text: str) -> set[str]:
    return set(FUND_CODE_RE.findall(text))


def _normalize_scope(raw: object, query: str, allowed_codes: set[str]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("基金范围结果必须是 JSON 对象")
    scope = FundScope.model_validate({**raw, "query": query})
    seen: set[str] = set()
    funds = []
    for fund in scope.funds:
        if fund.fund_code not in allowed_codes:
            raise ValueError(f"范围结果包含未确认基金代码: {fund.fund_code}")
        if fund.fund_code in seen:
            continue
        seen.add(fund.fund_code)
        funds.append(fund.model_dump())
    scope.funds = [FundTarget.model_validate(fund) for fund in funds]
    scope.total_count = len(funds)
    if scope.coverage_status == "confirmed" and scope.missing_or_uncertain:
        scope.coverage_status = "incomplete"
    return scope.model_dump()


def _parse_scope_response(
    content: object,
    query: str,
    allowed_codes: set[str],
    *,
    route: RouteResult | None = None,
    original_query: str | None = None,
    history_text: str = "",
) -> dict[str, Any]:
    """Parse and validate the final scope JSON returned by the model."""
    if not isinstance(content, str) or not content.strip():
        raise ValueError("基金范围确认未返回 JSON 内容")
    raw = json.loads(extract_json_block(content))
    if not isinstance(raw, dict):
        raise ValueError("基金范围结果必须是 JSON 对象")
    context_fields = {"scope_basis", "resolved_query", "needs_clarification"}
    pending = route is not None and route.needs_clarification is None
    # 兼容已完成旧 LLM 路由的 checkpoint；本地分类路径必须在这里完成上下文解析。
    if pending or "resolved_query" in raw:
        if not context_fields.issubset(raw):
            raise ValueError("基金范围结果缺少上下文字段")
        context = _parse_route(json.dumps({
            "intent": "fund_query", **{key: raw[key] for key in context_fields},
        }, ensure_ascii=False), original_query or query, history_text)
        # 仅允许实际引用的历史代码；其余基金代码仍必须来自当前问题或工具。
        allowed_codes = allowed_codes | {
            basis.value for basis in context.scope_basis if basis.kind == "fund_code"
        }
    return _normalize_scope(raw, query, allowed_codes)


def _scope_update(scope: dict, route: RouteResult | None, tool_log: list[dict]) -> dict:
    update = {"fund_scope": scope, "fund_scope_error": None, "tool_call_log": tool_log}
    if route and scope.get("resolved_query"):
        needs_clarification = scope["needs_clarification"] or not scope["funds"] or (
            bool(scope["missing_or_uncertain"])
            and not any(basis["kind"] == "sector" for basis in scope["scope_basis"])
        )
        scope["needs_clarification"] = needs_clarification
        update["route_result"] = route.model_copy(update={
            "resolved_query": scope["resolved_query"],
            "scope_basis": [ScopeBasis.model_validate(basis) for basis in scope["scope_basis"]],
            "needs_clarification": needs_clarification,
        })
    return update


async def fund_scope_node(state: MultiAgentState) -> dict[str, Any]:
    original_query = _latest_user_query(state)
    route = state.get("route_result")
    query = (route.resolved_query if route else "") or original_query
    if not query:
        return {"fund_scope": None, "fund_scope_error": "未找到用户问题"}

    tools = _get_scope_tools()
    if not tools:
        return {
            "fund_scope": None,
            "fund_scope_error": "基金范围确认工具不可用",
        }

    llm_base = create_chat_llm(temperature=0)
    llm = llm_base.bind_tools(tools)
    tools_by_name = {tool.name: tool for tool in tools}
    history_text = request_history_for_prompt(original_query, state.get("messages", []))
    scope_prompt = FUND_SCOPE_SYSTEM_PROMPT
    if route:
        scope_prompt += "\n\nROUTE_SCOPE_BASIS:\n" + json.dumps(
            [basis.model_dump() for basis in route.scope_basis], ensure_ascii=False,
        )
    scope_prompt += "\n\n当前用户原文（补全问题不得丢失其中的条件）：\n" + original_query
    if history_text:
        scope_prompt += (
            "\n\n以下是最近几轮对话历史，仅用于理解当前问题中的省略、指代和基金范围。"
            "当前用户问题优先，不要把历史中未被当前问题引用的基金擅自加入范围：\n"
            f"{history_text}"
        )
    messages = [
        SystemMessage(content=scope_prompt),
        HumanMessage(content=query),
    ]
    allowed_codes = _codes_from_text(query)
    tool_log: list[dict] = []

    try:
        for _ in range(MAX_FUND_SCOPE_TOOL_ROUNDS):
            response = await llm_ainvoke(llm, messages)
            messages.append(response)
            if not response.tool_calls:
                try:
                    scope = _parse_scope_response(
                        response.content,
                        query,
                        allowed_codes,
                        route=route, original_query=original_query, history_text=history_text,
                    )
                    return _scope_update(scope, route, tool_log)
                except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                    logger.warning(
                        "[FundScope] Invalid final JSON: %s; content=%r",
                        exc,
                        str(response.content)[:500],
                    )
                    break

            for index, call in enumerate(response.tool_calls):
                name = call.get("name", "")
                args = call.get("args") or {}
                call_id = call.get("id") or f"scope_call_{index}"
                tool_log.append({"agent": "fund_scope_agent", "name": name, "args": args})
                if name not in tools_by_name:
                    raise ValueError(f"工具不可用: {name}")
                else:
                    result = await tools_by_name[name].ainvoke(args)
                    content = result if isinstance(result, str) else str(result)
                    # 现有 MCP 适配器和 rag-mcp 将异常转换成这两种文本前缀。
                    if content.lstrip().startswith(("工具调用失败:", "工具执行失败:")):
                        raise RuntimeError(content)
                    allowed_codes.update(_codes_from_text(content))
                from langchain_core.messages import ToolMessage
                messages.append(ToolMessage(
                    tool_call_id=call_id,
                    name=name,
                    content=content,
                ))

        for retry in range(MAX_FUND_SCOPE_JSON_RETRIES):
            response = await llm_ainvoke(llm_base, messages + [
                HumanMessage(content=(
                    "请根据已完成的工具调用结果，立即输出基金范围确认结果。"
                    "不要调用工具，不要解释，不要输出 Markdown；必须只输出符合系统提示词的 JSON 对象。"
                )),
            ])
            try:
                scope = _parse_scope_response(
                    response.content,
                    query,
                    allowed_codes,
                    route=route, original_query=original_query, history_text=history_text,
                )
                logger.info(
                    "[FundScope] Recovered final JSON on retry %s/%s",
                    retry + 1,
                    MAX_FUND_SCOPE_JSON_RETRIES,
                )
                return _scope_update(scope, route, tool_log)
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                logger.warning(
                    "[FundScope] Invalid JSON retry %s/%s: %s; content=%r",
                    retry + 1,
                    MAX_FUND_SCOPE_JSON_RETRIES,
                    exc,
                    str(response.content)[:500],
                )

        raise ValueError("基金范围确认未能输出有效 JSON")
    except (json.JSONDecodeError, ValidationError, ValueError) as exc:
        logger.warning("[FundScope] Invalid scope result: %s", exc)
        return {
            "fund_scope": None,
            "fund_scope_error": str(exc),
            "tool_call_log": tool_log,
        }
    except Exception as exc:
        logger.exception("[FundScope] Scope confirmation failed")
        return {
            "fund_scope": None,
            "fund_scope_error": f"基金范围确认失败: {exc}",
            "tool_call_log": tool_log,
        }
