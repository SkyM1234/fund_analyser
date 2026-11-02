import asyncio
import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.fund_scope_agent import _parse_scope_response, fund_scope_node
from app.agent.multi_agent_controller import (
    after_fund_scope, build_multi_agent_graph, route_after_intent, should_continue_planning,
)
from app.agent.supervisor import _generate_new_plan
from app.services.router import RouteResult, route_query


def scope_response(query="159103的持仓", basis=None, **changes):
    return {
        "resolved_query": query,
        "scope_basis": basis if basis is not None else [
            {"kind": "fund_code", "value": "159103", "source": "current"},
        ],
        "needs_clarification": False,
        "funds": [{"fund_code": "159103"}],
        "coverage_status": "confirmed",
        **changes,
    }


class LocalRoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_all_accepted_labels_skip_llm_without_faking_context(self):
        cases = {
            "fund_query": ("科创债ETF万家的规模", "fund_scope"),
            "fund_screening": ("哪些基金持有宁德时代", "supervisor"),
            "general_finance": ("什么是ETF", "direct_answer"),
            "sensitive": ("推荐一只基金", "sensitive_refusal"),
            "out_of_scope": ("今天天气如何", "out_of_scope_refusal"),
            "chitchat": ("给我讲个笑话", "direct_answer"),
        }
        for intent, (query, branch) in cases.items():
            with self.subTest(intent=intent), patch("app.services.router.classify_local", new=AsyncMock(return_value={
                "intent": intent, "stage": "classifier", "needs_clarification": False,
            })) as local, patch("app.services.router._llm_classify", new=AsyncMock()) as llm:
                route = await route_query(query)
            local.assert_awaited_once_with(query)
            llm.assert_not_awaited()
            self.assertIsNone(route.needs_clarification)
            self.assertEqual(route.resolved_query, "")
            self.assertEqual(route.scope_basis, [])
            self.assertEqual(route_after_intent({"route_result": route}), branch)

    async def test_rejection_and_local_errors_fall_back_instead_of_asking_user(self):
        for failure in [None, RuntimeError("model unavailable")]:
            expected = RouteResult(intent="general_finance", resolved_query="ETF是什么")
            with self.subTest(failure=failure), patch("app.services.router.classify_local", new=AsyncMock(
                return_value={"intent": None, "needs_clarification": True}, side_effect=failure,
            )), patch("app.services.router._llm_classify", new=AsyncMock(return_value=expected)) as llm:
                self.assertEqual(await route_query("ETF是什么"), expected)
            llm.assert_awaited_once()

    async def test_context_dependent_queries_bypass_query_only_classifier(self):
        history = [HumanMessage(content="159103和159104的持仓"), AIMessage(content="请补充具体基金名称或代码。")]
        for query in ["它的费率呢", "其中规模超过10亿的有哪些", "159103", "科创债ETF万家", "规模超过10亿"]:
            for messages in [history, history + [HumanMessage(content=query)]]:
                with self.subTest(query=query), patch("app.services.router.classify_local", new=AsyncMock()) as local, patch(
                    "app.services.router._llm_classify", new=AsyncMock(return_value=RouteResult(intent="fund_query")),
                ) as llm:
                    await route_query(query, messages)
                local.assert_not_awaited()
                llm.assert_awaited_once_with(query, messages)

    async def test_new_topic_with_history_still_uses_local_classification(self):
        with patch("app.services.router.classify_local", new=AsyncMock(return_value={
            "intent": "fund_screening", "stage": "classifier",
        })) as local, patch("app.services.router._llm_classify", new=AsyncMock()) as llm:
            result = await route_query("哪些基金持有宁德时代", [HumanMessage(content="159103的持仓")])
        local.assert_awaited_once()
        llm.assert_not_awaited()
        self.assertEqual(result.scope_basis, [])

    async def test_cancellation_does_not_start_fallback_llm(self):
        with patch("app.services.router.classify_local", new=AsyncMock(side_effect=asyncio.CancelledError)), patch(
            "app.services.router._llm_classify", new=AsyncMock(),
        ) as llm, self.assertRaises(asyncio.CancelledError):
            await route_query("159103的持仓")
        llm.assert_not_awaited()


class ScopeContextIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def run_scope(self, query, raw, history=()):
        with patch("app.agent.fund_scope_agent._get_scope_tools", return_value=[MagicMock(name="tool")]), patch(
            "app.agent.fund_scope_agent.create_chat_llm",
        ), patch("app.agent.fund_scope_agent.llm_ainvoke", new=AsyncMock(return_value=AIMessage(
            content=json.dumps(raw, ensure_ascii=False),
        ))) as invoke:
            result = await fund_scope_node({
                "messages": [*history, HumanMessage(content=query)],
                "route_result": RouteResult(intent="fund_query", needs_clarification=None),
            })
        return result, invoke

    async def test_scope_finishes_context_in_its_existing_call(self):
        result, invoke = await self.run_scope("159103的持仓", scope_response())
        invoke.assert_awaited_once()
        self.assertEqual(result["route_result"].resolved_query, "159103的持仓")
        self.assertIs(result["route_result"].needs_clarification, False)
        self.assertEqual(result["route_result"].scope_basis[0].value, "159103")
        self.assertEqual(after_fund_scope(result), "supervisor")

    async def test_ambiguity_clarifies_without_a_planning_call(self):
        result, invoke = await self.run_scope("基金的费率", scope_response(
            "基金的费率", [], funds=[], needs_clarification=True,
        ))
        invoke.assert_awaited_once()
        self.assertEqual(after_fund_scope(result), "clarification")
        self.assertTrue(result["route_result"].needs_clarification)

    async def test_sector_coverage_uses_newly_extracted_basis(self):
        query = "新能源板块的基金规模（如159103）"
        result, invoke = await self.run_scope(query, scope_response(
            query, [{"kind": "sector", "value": "新能源", "source": "current"}],
            coverage_status="incomplete", missing_or_uncertain=["候选集合覆盖不全"],
        ))
        invoke.assert_awaited_once()
        self.assertIsNone(result["fund_scope_error"])
        self.assertEqual(after_fund_scope(result), "supervisor")
        self.assertFalse(result["route_result"].needs_clarification)

    def test_selected_history_only_and_no_invented_context(self):
        route = RouteResult(intent="fund_query", needs_clarification=None)
        raw = scope_response("159103的费率", [{"kind": "fund_code", "value": "159103", "source": "history"}])
        scope = _parse_scope_response(json.dumps(raw), "它的费率呢", set(), route=route,
                                      history_text="159103和159104的持仓")
        self.assertEqual(scope["funds"][0]["fund_code"], "159103")
        for changes in [
            {"resolved_query": "159103与159104的费率"},
            {"scope_basis": [{"kind": "fund_code", "value": "159103", "source": "current"}]},
            {"funds": [{"fund_code": "159104"}]},
            {"needs_clarification": None},
        ]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                _parse_scope_response(json.dumps({**raw, **changes}), "它的费率呢", set(),
                                      route=route, history_text="159103和159104的持仓")
        with self.assertRaisesRegex(ValueError, "缺少上下文字段"):
            _parse_scope_response('{"funds":[]}', "159103的持仓", {"159103"}, route=route)


class PlanningContextIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_accepted_fund_query_uses_only_scope_and_planning_llm_calls(self):
        query = "159103的持仓"
        plan = {
            "plan": [{"task_id": "t1", "task_type": "rag_search", "assigned_agent": "rag_agent",
                      "description": "查询持仓", "fund_codes": ["159103"], "query": query,
                      "depends_on": [], "status": "pending"}],
            "reasoning": "查询已确认基金", "resolved_query": query, "needs_clarification": False,
        }
        with patch("app.services.router.classify_local", new=AsyncMock(return_value={
            "intent": "fund_query", "stage": "classifier",
        })), patch("app.services.router._llm_classify", new=AsyncMock()) as routing, patch(
            "app.agent.fund_scope_agent._get_scope_tools", return_value=[MagicMock(name="tool")],
        ), patch("app.agent.fund_scope_agent.create_chat_llm"), patch(
            "app.agent.fund_scope_agent.llm_ainvoke", new=AsyncMock(return_value=AIMessage(content=json.dumps(scope_response()))),
        ) as scope, patch("app.agent.supervisor.ChatOpenAI"), patch(
            "app.agent.supervisor.llm_ainvoke", new=AsyncMock(return_value=AIMessage(content=json.dumps(plan))),
        ) as planning:
            graph = build_multi_agent_graph(InMemorySaver())
            result = await graph.ainvoke({"messages": [HumanMessage(content=query)]},
                {"configurable": {"thread_id": "local-query-call-count"}}, interrupt_before=["task_dispatcher"])
        routing.assert_not_awaited()
        scope.assert_awaited_once()
        planning.assert_awaited_once()
        self.assertEqual(result["route_result"].resolved_query, query)
        self.assertEqual(result["plan"][0]["fund_codes"], ["159103"])

    async def test_screening_can_clarify_inside_planning_call(self):
        response = {"plan": [], "reasoning": "缺少筛选标准", "resolved_query": "筛选基金", "needs_clarification": True}
        with patch("app.agent.supervisor.ChatOpenAI"), patch("app.agent.supervisor.llm_ainvoke", new=AsyncMock(
            return_value=AIMessage(content=json.dumps(response)),
        )) as invoke:
            update = await _generate_new_plan("筛选基金", RouteResult(intent="fund_screening", needs_clarification=None), [])
        invoke.assert_awaited_once()
        self.assertIsNone(update["planning_error"])
        self.assertEqual(should_continue_planning(update), "clarification")
        self.assertEqual(update["plan"].tasks, [])

    async def test_screening_plan_completes_context_and_drops_stale_scope(self):
        response = {
            "plan": [{"task_id": "t1", "task_type": "rag_search", "assigned_agent": "rag_agent",
                      "description": "按持仓反查基金", "fund_codes": [], "query": "哪些基金持有宁德时代",
                      "depends_on": [], "status": "pending"}],
            "reasoning": "全局检索", "resolved_query": "哪些基金持有宁德时代", "needs_clarification": False,
        }
        with patch("app.agent.supervisor.ChatOpenAI"), patch("app.agent.supervisor.llm_ainvoke", new=AsyncMock(
            return_value=AIMessage(content=json.dumps(response)),
        )) as invoke:
            update = await _generate_new_plan("哪些基金持有宁德时代", RouteResult(intent="fund_screening", needs_clarification=None),
                                              [HumanMessage(content="159103的持仓")], {"funds": [{"fund_code": "159103"}]})
        invoke.assert_awaited_once()
        self.assertIsNone(update["planning_error"])
        self.assertEqual(update["plan"].tasks[0]["fund_codes"], [])
        self.assertEqual(should_continue_planning({
            "route_result": update["route_result"], "plan": update["plan"].tasks,
        }), "task_dispatcher")

    async def test_graph_routes_planning_clarification_to_user(self):
        with patch("app.agent.multi_agent_controller.route_query", new=AsyncMock(return_value=RouteResult(
            intent="fund_screening", needs_clarification=None,
        ))), patch("app.agent.supervisor.ChatOpenAI"), patch("app.agent.supervisor.llm_ainvoke", new=AsyncMock(
            return_value=AIMessage(content=json.dumps({"plan": [], "reasoning": "条件不足",
                "resolved_query": "筛选基金", "needs_clarification": True})),
        )) as invoke:
            graph = build_multi_agent_graph(InMemorySaver())
            result = await graph.ainvoke({"messages": [HumanMessage(content="筛选基金")]},
                                        {"configurable": {"thread_id": "screening-clarification"}})
        invoke.assert_awaited_once()
        self.assertIn("筛选条件", result["final_answer"])
        self.assertEqual(result["plan"], [])
