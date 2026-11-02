"""加载真实本地模型，验证已接受样例跳过路由 LLM；不调用外部 LLM API。

Docker: docker compose run --rm --no-deps -T backend python -m scripts.verify_local_intent
"""
import asyncio
import json
from time import perf_counter
from unittest.mock import AsyncMock, patch

from app.services.local_intent import classify_local
from app.services.router import route_query

QUERIES = {
    "159103的持仓": "fund_query",
    "哪些基金持有宁德时代": "fund_screening",
    "什么是ETF": "general_finance",
    "推荐一只基金": "sensitive",
}


async def main():
    start = perf_counter()
    accepted = 0
    for query, expected in QUERIES.items():
        local = await classify_local(query)
        print(json.dumps({"query": query, "intent": local["intent"], "stage": local["stage"]}, ensure_ascii=False), flush=True)
        if local["intent"] is None:
            continue
        assert local["intent"] == expected, f"本地接受了错误意图：{query}"
        accepted += 1
        with patch("app.services.router._llm_classify", new=AsyncMock(
            side_effect=AssertionError("本地已接受的问题不应调用路由 LLM"),
        )) as llm:
            route = await route_query(query)
        llm.assert_not_awaited()
        assert route.needs_clarification is None and route.intent == expected
    assert accepted > 0, "全部样例均被拒识，请检查启用路由、模型和阈值"
    print(json.dumps({
        "samples": len(QUERIES), "accepted": accepted,
        "rejected": len(QUERIES) - accepted, "accepted_routing_llm_calls": 0,
        "seconds_including_load": round(perf_counter() - start, 2),
    }), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
