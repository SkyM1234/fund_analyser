"""多Agent架构的主控制器 - LangGraph编排"""
import copy
import logging
import time
from datetime import datetime
from typing import Literal
from pathlib import Path

from langgraph.graph import StateGraph, START, END
from langchain_core.runnables.graph import Edge
from langgraph.types import Send
from langgraph.checkpoint.base import BaseCheckpointSaver

from app.agent.multi_agent_state import (
    MultiAgentState,
    PlanExecution,
    get_blocked_tasks,
    get_ready_tasks,
    is_plan_complete,
)
from app.agent.state_reducers import CLEARED, PlanPatches, TaskPatch
from app.agent.supervisor import _new_plan_update, supervisor_node
from app.agent.fund_scope_agent import fund_scope_node
from app.agent.rag_agent import rag_agent_node
from app.agent.market_agent import market_agent_node
from app.agent.arbiter_agent import arbiter_agent_node
from app.agent.analysis_agent import analysis_agent_node
from app.agent.compliance_agent import compliance_agent_node
from app.agent.synthesizer import synthesizer_node
from app.agent.reflection_agent import global_reflection_node
from app.services.router import RouteClassificationError, route_query
from app.core.config import get_settings
from app.core.llm_concurrency import llm_ainvoke

logger = logging.getLogger(__name__)

MAX_COMPLIANCE_RETRIES = 1  # 合规不通过后最多允许 synthesizer 重新生成的次数


# ===== 路由节点 =====
async def route_node(state: MultiAgentState):
    """新一轮入口：识别意图，清理上一轮执行状态。"""
    messages = state["messages"]

    if not messages:
        raise RouteClassificationError("未找到用户问题")

    # 获取最新用户消息
    user_msg = None
    for msg in reversed(messages):
        if hasattr(msg, "type") and msg.type == "human":
            user_msg = msg.content
            break

    if not user_msg:
        raise RouteClassificationError("未找到用户问题")

    # 传入完整历史，让路由器在追问场景下能结合上下文识别基金和意图
    route_result = await route_query(user_msg, history_messages=messages)
    logger.info(f"[Route] intent={route_result.intent}")
    # checkpoint 恢复从待执行节点继续，不重新经过 START；仅新问题在此重置。
    return {
        **_new_plan_update([]),
        "route_result": route_result,
        "fund_scope": None,
        "fund_scope_error": None,
        "token_usage": CLEARED,
        "tool_call_log": CLEARED,
    }


# ===== 路由后置分支：敏感问题硬拦截 =====
def route_after_intent(
    state: MultiAgentState,
) -> Literal[
    "fund_scope",
    "supervisor",
    "direct_answer",
    "out_of_scope_refusal",
    "sensitive_refusal",
    "clarification",
]:
    """route 节点之后的硬性分支：intent == sensitive or out_of_scope 时直接拒绝，不进入 supervisor 规划。
    """
    route_result = state.get("route_result")
    intent = route_result.intent if route_result is not None else None

    if intent == "sensitive":
        logger.info("[Router] intent=sensitive, short-circuit to sensitive_refusal")
        return "sensitive_refusal"
    if intent == "out_of_scope":
        logger.info("[Router] intent=out_of_scope, short-circuit to out_of_scope_refusal")
        return "out_of_scope_refusal"
    if route_result is not None and route_result.needs_clarification:
        return "clarification"
    if intent == "fund_screening":
        logger.info("[Router] intent=fund_screening, using complete fresh retrieval")
        return "supervisor"
    if intent in ("chitchat", "general_finance"):
        logger.info("[Router] intent=%s, short-circuit to direct_answer", intent)
        return "direct_answer"
    if intent == "fund_query":
        return "fund_scope"
    raise RouteClassificationError("缺少有效路由结果")


def after_fund_scope(
    state: MultiAgentState,
) -> Literal["supervisor", "planning_failure", "clarification"]:
    """只让已确认范围的具体基金问题进入任务规划。"""
    route_result = state.get("route_result")
    intent = route_result.intent if route_result is not None else None
    scope = state.get("fund_scope")

    # 条件筛选允许没有预先枚举出的固定基金集合，由后续全局检索处理。
    if intent == "fund_screening":
        return "supervisor"
    if state.get("fund_scope_error"):
        return "planning_failure"
    if scope and scope.get("needs_clarification"):
        return "clarification"
    if scope is not None and not scope.get("funds"):
        return "clarification"
    if scope and scope.get("missing_or_uncertain") and not any(
        basis.kind == "sector" for basis in (route_result.scope_basis if route_result else [])
    ):
        return "clarification"
    if scope and scope.get("funds"):
        return "supervisor"
    logger.warning(
        "[FundScope] No usable fund scope for intent=%s: %s",
        intent,
        state.get("fund_scope_error"),
    )
    return "planning_failure"


def clarification_node(state: MultiAgentState):
    """仅请求补充用户信息，不把模型或工具异常伪装成对象缺失。"""
    from langchain_core.messages import AIMessage

    route = state.get("route_result")
    scope = state.get("fund_scope")
    if scope is not None:
        answer = "暂时无法唯一确认你要查询的基金范围，请补充基金代码、完整名称或更具体的板块名称。"
    elif route and route.intent == "fund_query":
        answer = "请明确你指的是哪只或哪些基金，可以提供基金代码、完整名称或板块名称。"
    else:
        answer = "请补充你要查询的具体内容或筛选条件。"
    return {
        "final_answer": answer,
        "messages": [AIMessage(content=answer)],
        "synthesis_complete": True,
    }


# ===== 敏感问题拒绝处理 =====
def handle_sensitive_refusal(state: MultiAgentState):
    """敏感问题（投资建议/推荐/收益预测）的固定拒绝话术，由 route_after_intent 硬拦截触发。"""
    refusal_message = """抱歉，我不能提供具体的投资建议、基金推荐或收益预测。

作为基金年报分析助手，我可以帮助您：
- 查询基金的基本信息（规模、费率、基金经理等）
- 了解基金的持仓情况和投资策略
- 对比不同基金的历史数据和配置
- 解释基金相关的专业概念

有其他问题欢迎继续提问！"""

    from langchain_core.messages import AIMessage

    return {
        "final_answer": refusal_message,
        "messages": [AIMessage(content=refusal_message)],
    }

async def direct_answer_node(state: MultiAgentState):
    """回答通用金融知识或闲聊问题，不创建任务计划。"""
    from langchain_core.messages import HumanMessage
    from langchain_openai import ChatOpenAI
    from app.tools.token_usage import record_usage

    route_result = state.get("route_result")
    intent = route_result.intent if route_result is not None else "general_finance"
    user_query = next(
        (
            message.content
            for message in reversed(state.get("messages", []))
            if isinstance(message, HumanMessage)
        ),
        "",
    )

    if intent == "chitchat":
        answer = "你好！我是基金分析助手，可以帮助你了解基金概念、查询基金信息和进行客观数据分析。"
        return {
            "draft_answer": answer,
            "synthesis_complete": True,
            "compliance_passed": True,
            "compliance_reason": None,
            "compliance_retry_count": 0,
        }

    settings = get_settings()
    llm = ChatOpenAI(
        base_url=settings.LLM_BASE_URL,
        api_key=settings.LLM_API_KEY,
        model=settings.LLM_MODEL,
        temperature=0.4,
    )
    response = await llm_ainvoke(llm, [
        {
            "role": "system",
            "content": (
                "你是基金分析助手。回答通用金融知识问题，保持客观、简洁、易懂；"
                "结合历史理解当前问题中的省略和指代，新话题不继承旧对象；"
                "必要信息不足或指代有歧义时，直接请用户补充，不猜测。"
                "不要提供具体投资建议、基金推荐、收益预测或买卖指令。"
            ),
        },
        {"role": "user", "content": _direct_answer_prompt(user_query, state)},
    ])
    return {
        "draft_answer": response.content,
        "synthesis_complete": True,
        "compliance_passed": True,
        "compliance_reason": None,
        "compliance_retry_count": 0,
        "token_usage": record_usage("direct_answer", response),
    }


def _direct_answer_prompt(user_query: str, state: MultiAgentState) -> str:
    """为通用金融追问补充最近几轮对话上下文。"""
    from app.tools.conversation_utils import request_history_for_prompt

    history_text = request_history_for_prompt(user_query, state.get("messages", []))
    route = state.get("route_result")
    if route and route.resolved_query:
        user_query = f"当前用户原文：{user_query}\n补全后的问题：{route.resolved_query}"
    if not history_text:
        return user_query
    return (
        f"{user_query}\n\n"
        "以下是最近几轮对话历史，仅用于理解当前问题中的省略和指代。"
        "请以当前问题为准，不要将历史回答中未明确支持的内容当作事实：\n"
        f"{history_text}"
    )


def handle_out_of_scope_refusal(state: MultiAgentState):
    """越出基金助手能力范围时固定拒答，避免进入检索或市场工具。"""
    from langchain_core.messages import AIMessage

    refusal_message = (
        "抱歉，我目前只支持基金相关信息查询、客观数据分析和金融概念解释，"
        "无法处理该领域的问题。"
    )
    return {
        "final_answer": refusal_message,
        "messages": [AIMessage(content=refusal_message)],
    }


def prepare_task_dispatch_node(state: MultiAgentState):
    """持久化当前批次的 running 状态，再交给 Send 路由并发分发。

    条件边不能写状态，因此不能在 Send 分支副本中临时修改 plan。这里先在主
    状态写入小粒度 patch，确保任务的生命周期状态不会因并发合并而丢失。
    """
    ready_tasks = get_ready_tasks(state)
    if not ready_tasks:
        return {"dispatch_task_ids": []}

    now = time.monotonic()
    ready_ids = [task["task_id"] for task in ready_tasks]
    logger.info(f"[Dispatcher] Fan-out {len(ready_tasks)} tasks in parallel: {list(ready_ids)}")
    return {
        "plan": PlanPatches([
            TaskPatch(
                task_id=task_id,
                changes={"status": "running", "started_at": now},
            )
            for task_id in ready_ids
        ]),
        "dispatch_task_ids": ready_ids,
    }

# ===== 任务调度路由函数 =====
# 注意：Send 只能从 add_conditional_edges 的路由函数返回，不能从普通 node 返回
# （普通 node 的返回值会被当作状态更新字典处理，返回 list[Send] 会触发 InvalidUpdateError: Expected dict, got [Send(...), ...]）。
# 因此 dispatch_tasks 不注册为节点，而是直接作为 supervisor / batch_reflection 之后的条件边使用。
def dispatch_tasks(state: MultiAgentState) -> list[Send] | Literal["synthesizer"]:
    """将已持久化为 running 的任务作为独立不可变输入并发分发。"""
    ready_ids = state.get("dispatch_task_ids", [])
    if not ready_ids:
        logger.info("[Dispatcher] No prepared tasks, moving to synthesizer")
        return "synthesizer"

    tasks_by_id = {task["task_id"]: task for task in state.get("plan", [])}
    sub_results = state.get("sub_results", {})
    sends = []
    for task_id in ready_ids:
        task = tasks_by_id.get(task_id)
        if task is None:
            logger.error("[Dispatcher] Prepared task %s disappeared from plan", task_id)
            continue
        agent_name = task.get("assigned_agent", "")
        dependency_results = {
            dependency_id: copy.deepcopy(
                sub_results.get(
                    dependency_id,
                    tasks_by_id[dependency_id].get(
                        "result",
                        "Dependency completed without a saved result.",
                    ),
                )
            )
            for dependency_id in task.get("depends_on", [])
        }
        task_input = copy.deepcopy(task)
        task_input["dependency_results"] = dependency_results
        task_state = {
            "messages": state.get("messages", []),
            "route_result": state.get("route_result"),
            "fund_scope": state.get("fund_scope"),
            "task_input": task_input,
            "current_task_id": task_id,
            "current_agent": agent_name,
        }
        if agent_name == "rag_agent":
            sends.append(Send("rag_agent", task_state))
        elif agent_name == "market_agent":
            sends.append(Send("market_agent", task_state))
        elif agent_name == "arbiter_agent":
            sends.append(Send("arbiter_agent", task_state))
        elif agent_name == "analysis_agent":
            sends.append(Send("analysis_agent", task_state))
        else:
            sends.append(Send("agent_error_handler", task_state))

    return sends or "synthesizer"


def block_dependent_tasks_node(state: MultiAgentState):
    """将失败或阻断依赖的下游任务标记为 blocked，而非继续派发。"""
    blocked_tasks = get_blocked_tasks(state)
    if not blocked_tasks:
        return {}

    blocked_ids = [task["task_id"] for task in blocked_tasks]
    known_blockers = {
        task["task_id"]
        for task in state.get("plan", [])
        if task["status"] in ("failed", "blocked")
    }
    known_blockers.update(state.get("failed_tasks", []))
    known_blockers.update(state.get("blocked_tasks", []))

    patches = []
    results = {}
    for task in blocked_tasks:
        blocking_dependencies = [
            dep_id for dep_id in task.get("depends_on", [])
            if dep_id in known_blockers
        ]
        result = (
            "未执行：依赖任务 "
            f"{', '.join(blocking_dependencies)} 未成功完成，当前任务已阻断。"
        )
        patches.append(TaskPatch(
            task_id=task["task_id"],
            changes={
                "status": "blocked",
                "error": result,
                "result": result,
            },
        ))
        results[task["task_id"]] = result
        known_blockers.add(task["task_id"])

    logger.warning("[DependencyBlocker] Blocked tasks: %s", blocked_ids)
    return {
        "plan": PlanPatches(patches),
        "blocked_tasks": blocked_ids,
        "sub_results": results,
    }


# ===== 条件路由函数 =====
def should_continue_planning(state: MultiAgentState):
    """决定是否进入下一批调度。"""
    if state.get("planning_error"):
        return "planning_failure"
    route = state.get("route_result")
    if route and route.needs_clarification is True:
        return "clarification"

    plan = state.get("plan", [])

    if not plan:
        return "synthesizer"

    if is_plan_complete(state):
        logger.info("[Router] All tasks completed, moving to synthesizer")
        return "synthesizer"

    if get_blocked_tasks(state):
        return "dependency_blocker"

    if get_ready_tasks(state):
        return "task_dispatcher"

    logger.warning("[Router] Plan has no ready tasks before completion, moving to synthesizer")
    return "synthesizer"


def handle_planning_failure(state: MultiAgentState):
    """计划未通过硬校验时直接结束，不让非法 DAG 进入执行或汇总。"""
    error = state.get("planning_error") or state.get(
        "fund_scope_error",
        "任务规划校验失败",
    )
    message = f"抱歉，系统未能生成可安全执行的任务计划：{error}"

    from langchain_core.messages import AIMessage

    return {
        "final_answer": message,
        "messages": [AIMessage(content=message)],
    }


def after_batch_reflection(state: MultiAgentState):
    """global_reflection 完成后：有待调度任务（含澄清任务）→ 分发，否则 → synthesizer。

    clarification_round 在 global_reflection_node 内已自增并受 MAX_CLARIFICATION_ROUNDS 上限控制，
    此处只需判断计划里是否还有 pending 任务即可，不再额外判断轮次。
    """
    plan = state.get("plan", [])
    has_pending = any(t["status"] == "pending" for t in plan)
    if not has_pending and (not plan or is_plan_complete(state)):
        logger.info("[Router] All tasks done after global reflection, moving to synthesizer")
        return "synthesizer"
    if get_blocked_tasks(state):
        logger.info("[Router] Blocking tasks with unsuccessful dependencies")
        return "dependency_blocker"
    if get_ready_tasks(state):
        logger.info("[Router] Pending tasks after global reflection, dispatching next batch")
        return "task_dispatcher"
    logger.warning("[Router] Pending tasks are not runnable after global reflection, moving to synthesizer")
    return "synthesizer"


def check_compliance(state: MultiAgentState) -> Literal["end", "synthesizer_retry", "compliance_failure"]:
    """检查合规结果

    不通过时：若合规重试次数未超过上限，回到 synthesizer 带着失败原因重新生成答案；
    超过上限则放弃重试，走固定拒绝文案兜底。
    """
    compliance_passed = state.get("compliance_passed", True)

    if compliance_passed:
        return "end"

    # compliance_agent_node 在判定不通过时已将 compliance_retry_count 加 1，
    # 此处的值即"即将进行的重试序号"，因此用 <= 判断是否还在预算内
    retry_count = state.get("compliance_retry_count", 0)
    if retry_count <= MAX_COMPLIANCE_RETRIES:
        logger.warning(
            f"[Router] Compliance check failed (retry {retry_count}/{MAX_COMPLIANCE_RETRIES}), "
            f"back to synthesizer"
        )
        return "synthesizer_retry"

    logger.warning("[Router] Compliance check failed, retry budget exhausted, using fallback refusal")
    return "compliance_failure"


# ===== 合规通过后落盘最终答案 =====
def commit_answer_node(state: MultiAgentState):
    """合规检查通过后，才归档并将最终答案写入消息历史。

    synthesizer 每次执行（含合规重试）只产生 draft_answer。只有通过合规
    的草稿才会在这里提升为 final_answer，并追加一条 plan_history。
    """
    final_answer = state.get("draft_answer", "")
    messages = state.get("messages", [])
    user_query = ""
    for message in reversed(messages):
        if getattr(message, "type", None) == "human":
            user_query = message.content
            break

    plan_history = state.get("plan_history", [])
    current_round = PlanExecution(
        round_id=f"round_{len(plan_history) + 1}",
        user_query=user_query,
        plan=copy.deepcopy(state.get("plan", [])),
        results=copy.deepcopy(state.get("sub_results", {})),
        final_answer=final_answer,
        timestamp=datetime.now().isoformat(),
    )

    from langchain_core.messages import AIMessage

    return {
        "final_answer": final_answer,
        "plan_history": plan_history + [current_round],
        "messages": [AIMessage(content=final_answer)],
    }


# ===== 合规拒绝处理 =====
def handle_compliance_failure(state: MultiAgentState):
    """处理合规检查失败的情况"""
    reason = state.get("compliance_reason", "内容不符合合规要求")

    from langchain_core.messages import AIMessage

    refusal_message = f"""抱歉，我不能提供具体的投资建议、基金推荐或收益预测。

{reason}

作为基金年报分析助手，我可以帮助您：
- 查询基金的基本信息（规模、费率、基金经理等）
- 了解基金的持仓情况和投资策略
- 对比不同基金的历史数据和配置
- 解释基金相关的专业概念

有其他问题欢迎继续提问！"""

    return {
        "final_answer": refusal_message,
        "messages": [AIMessage(content=refusal_message)],
    }


# ===== Agent错误处理 =====
def handle_agent_error(state: MultiAgentState):
    """处理Unknown Agent错误

    当Supervisor分配了未知的Agent类型时触发，这通常表示Supervisor的LLM输出格式错误

    处理策略：
    1. 标记当前任务为failed
    2. 记录详细错误信息
    3. 触发反思节点尝试恢复
    """
    task_input = state.get("task_input")
    current_task_id = task_input["task_id"] if task_input else state.get("current_task_id")
    current_agent = state.get("current_agent", "unknown")

    logger.error(f"[AgentErrorHandler] System error - Unknown agent: {current_agent} for task: {current_task_id}")
    if not current_task_id:
        return {}

    error = f"系统错误: 未知的Agent类型 '{current_agent}'"
    result = f"系统错误：无法识别的Agent类型 '{current_agent}'，任务无法执行"
    changes = {
        "status": "failed",
        "error": error,
        "result": result,
    }
    if task_input:
        finished_at = time.monotonic()
        changes["finished_at"] = finished_at
        started_at = task_input.get("started_at")
        if started_at is not None:
            changes["duration_ms"] = (finished_at - started_at) * 1000

    return {
        "plan": TaskPatch(current_task_id, changes),
        "sub_results": {current_task_id: result},
        "failed_tasks": [current_task_id],
    }


# ===== 构建图 =====
def build_multi_agent_graph(checkpointer: BaseCheckpointSaver):
    """构建多Agent编排图（并行 fan-out 版本）"""

    graph = StateGraph(MultiAgentState)

    # 添加节点
    graph.add_node("route", route_node)
    graph.add_node("fund_scope", fund_scope_node)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("task_dispatcher", prepare_task_dispatch_node)
    graph.add_node("dependency_blocker", block_dependent_tasks_node)
    graph.add_node("rag_agent", rag_agent_node)
    graph.add_node("market_agent", market_agent_node)
    graph.add_node("arbiter_agent", arbiter_agent_node)
    graph.add_node("analysis_agent", analysis_agent_node)
    graph.add_node("batch_reflection", global_reflection_node)
    graph.add_node("synthesizer", synthesizer_node)
    graph.add_node("compliance", compliance_agent_node)
    graph.add_node("commit_answer", commit_answer_node)
    graph.add_node("compliance_failure_handler", handle_compliance_failure)
    graph.add_node("planning_failure_handler", handle_planning_failure)
    graph.add_node("sensitive_refusal", handle_sensitive_refusal)
    graph.add_node("out_of_scope_refusal", handle_out_of_scope_refusal)
    graph.add_node("direct_answer", direct_answer_node)
    graph.add_node("clarification", clarification_node)
    graph.add_node("agent_error_handler", handle_agent_error)

    # 构建流程
    graph.add_edge(START, "route")
    graph.add_conditional_edges(
        "route",
        route_after_intent,
        {
            "fund_scope": "fund_scope",
            "supervisor": "supervisor",
            "direct_answer": "direct_answer",
            "out_of_scope_refusal": "out_of_scope_refusal",
            "sensitive_refusal": "sensitive_refusal",
            "clarification": "clarification",
        }
    )
    graph.add_conditional_edges(
        "fund_scope",
        after_fund_scope,
        {
            "supervisor": "supervisor",
            "planning_failure": "planning_failure_handler",
            "clarification": "clarification",
        },
    )

    # Supervisor → 各专家 Agent（Send 并发 fan-out）或直接汇总
    graph.add_conditional_edges(
        "supervisor",
        should_continue_planning,
        {
            "rag_agent": "rag_agent",
            "market_agent": "market_agent",
            "arbiter_agent": "arbiter_agent",
            "analysis_agent": "analysis_agent",
            "agent_error_handler": "agent_error_handler",
            "task_dispatcher": "task_dispatcher",
            "dependency_blocker": "dependency_blocker",
            "planning_failure": "planning_failure_handler",
            "synthesizer": "synthesizer",
            "clarification": "clarification",
        }
    )
    graph.add_conditional_edges(
        "task_dispatcher",
        dispatch_tasks,
        {
            "rag_agent": "rag_agent",
            "market_agent": "market_agent",
            "arbiter_agent": "arbiter_agent",
            "analysis_agent": "analysis_agent",
            "agent_error_handler": "agent_error_handler",
            "synthesizer": "synthesizer",
        },
    )
    graph.add_conditional_edges(
        "dependency_blocker",
        should_continue_planning,
        {
            "task_dispatcher": "task_dispatcher",
            "dependency_blocker": "dependency_blocker",
            "synthesizer": "synthesizer",
        },
    )

    # 各专家 Agent 完成后汇入 batch_reflection。rag_agent/market_agent 内部已在
    # ReAct 循环耗尽轮次时原地重试（压缩执行轨迹后续跑，不跨节点/跨并行分支传状态），
    # 到这里的 failed 任务都是重试预算已用完的最终结果。
    graph.add_edge("rag_agent", "batch_reflection")
    graph.add_edge("market_agent", "batch_reflection")
    graph.add_edge("arbiter_agent", "batch_reflection")
    graph.add_edge("analysis_agent", "batch_reflection")
    graph.add_edge("agent_error_handler", "batch_reflection")

    # batch_reflection 完成后：继续调度下一批（Send 并发 fan-out）or 汇总
    graph.add_conditional_edges(
        "batch_reflection",
        after_batch_reflection,
        {
            "rag_agent": "rag_agent",
            "market_agent": "market_agent",
            "arbiter_agent": "arbiter_agent",
            "analysis_agent": "analysis_agent",
            "agent_error_handler": "agent_error_handler",
            "task_dispatcher": "task_dispatcher",
            "dependency_blocker": "dependency_blocker",
            "synthesizer": "synthesizer",
        }
    )

    # Synthesizer（汇总） → Compliance（合规检查）
    graph.add_edge("synthesizer", "compliance")
    graph.add_edge("direct_answer", "compliance")

    # Compliance → 落盘最终答案 或 回synthesizer重新生成 或 拒绝兜底
    graph.add_conditional_edges(
        "compliance",
        check_compliance,
        {
            "end": "commit_answer",
            "synthesizer_retry": "synthesizer",
            "compliance_failure": "compliance_failure_handler",
        }
    )

    graph.add_edge("commit_answer", END)
    graph.add_edge("compliance_failure_handler", END)
    graph.add_edge("planning_failure_handler", END)
    graph.add_edge("sensitive_refusal", END)
    graph.add_edge("out_of_scope_refusal", END)
    graph.add_edge("clarification", END)

    # 编译
    compiled = graph.compile(checkpointer=checkpointer)
    logger.info("[Graph] Multi-Agent Graph compiled successfully")
    return compiled


# ===== 可视化功能 =====
def export_graph_to_mermaid(checkpointer=None, output_file: str = None) -> str:
    """导出Graph为Mermaid图表

    Args:
        checkpointer: 检查点保存器（可选）
        output_file: 输出文件路径（可选），如果提供则写入文件

    Returns:
        Mermaid图表字符串
    """
    graph = build_multi_agent_graph(checkpointer)

    try:
        # 使用LangGraph内置的Mermaid导出
        mermaid_str = graph.get_graph().draw_mermaid()

        if output_file:
            output_path = Path(output_file)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(mermaid_str, encoding="utf-8")
            logger.info(f"[Graph] Mermaid diagram exported to {output_file}")

        return mermaid_str
    except Exception as e:
        logger.error(f"[Graph] Failed to export Mermaid: {e}")
        return ""


def export_graph_to_png(checkpointer=None, output_file: str = "docs/graph_architecture.png") -> bool:
    """导出Graph为PNG图片

    Args:
        checkpointer: 检查点保存器（可选）
        output_file: 输出文件路径

    Returns:
        是否成功导出

    Note:
        需要安装: pip install pygraphviz
        在Windows上需要先安装Graphviz: https://graphviz.org/download/
    """
    graph = build_multi_agent_graph(checkpointer)

    try:
        from IPython.display import Image

        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # 使用LangGraph内置的PNG导出
        png_data = graph.get_graph().draw_mermaid_png()

        with open(output_path, "wb") as f:
            f.write(png_data)

        logger.info(f"[Graph] PNG diagram exported to {output_file}")
        return True
    except ImportError as e:
        logger.warning(f"[Graph] PNG export requires pygraphviz: {e}")
        logger.info("[Graph] Install with: pip install pygraphviz")
        return False
    except Exception as e:
        logger.error(f"[Graph] Failed to export PNG: {e}")
        return False


def print_graph_structure(checkpointer=None):
    """打印Graph的结构信息（用于调试）

    Args:
        checkpointer: 检查点保存器（可选）
    """
    graph = build_multi_agent_graph(checkpointer)

    try:
        graph_obj = graph.get_graph()

        print("\n" + "="*60)
        print("Multi-Agent Graph Structure")
        print("="*60)

        # 节点列表
        nodes = list(graph_obj.nodes.keys())
        print(f"\n📦 Nodes ({len(nodes)}):")
        for node in nodes:
            print(f"  - {node}")

        # 边列表
        print(f"\n🔗 Edges:")
        for item in graph_obj.edges:
            if isinstance(item, Edge):
                source = item.source
                target = item.target
                conditional = item.conditional
                print(f"  {source} → {target} (is conditional: {conditional})")

        print("\n" + "="*60 + "\n")

    except Exception as e:
        logger.error(f"[Graph] Failed to print structure: {e}")


# ===== CLI工具 =====
if __name__ == "__main__":
    """命令行工具：生成Graph可视化"""

    # 设置日志
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s:%(lineno)d] %(message)s"
    )

    print("\n🎨 Multi-Agent Graph Visualization Tool\n")

    # 创建graph
    print("📊 Creating graph...")

    # 打印结构
    print_graph_structure()

    # 导出Mermaid
    curr_dir = Path(__file__).parent.parent.parent
    mermaid_file = curr_dir / "docs" / "graph_mermaid.md"
    print(f"📄 Exporting Mermaid diagram to {mermaid_file}...")
    mermaid_str = export_graph_to_mermaid(output_file=mermaid_file)
    if mermaid_str:
        print(f"   ✓ Mermaid diagram exported ({len(mermaid_str)} chars)")

    # 导出PNG
    png_file = curr_dir / "docs" / "graph_architecture.png"
    print(f"🖼️  Exporting PNG diagram to {png_file}...")
    if export_graph_to_png(output_file=png_file):
        print(f"   ✓ PNG diagram exported")
    else:
        print(f"   ✗ PNG export failed (pygraphviz not installed)")

    print("\n✅ Done!\n")
