import pytest
from pydantic_ai.messages import ModelRequest, ModelResponse, RetryPromptPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from packs.data_engineering.outputs.sql import SqlResult
from agents.runtime import AgentRequest, listen, load_agent, run_agent

SQL_AGENT = load_agent("sql-to-pyspark")


def model(*answers):
    def respond(messages, info):
        n = sum(isinstance(m, ModelRequest) and any(isinstance(p, RetryPromptPart) for p in m.parts) for m in messages)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, answers[min(n, len(answers) - 1)])])
    return FunctionModel(respond)


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_an_off_topic_request_is_declined_without_running_the_checks(anyio_backend):
    seen = []
    with listen(seen.append):
        result = await run_agent(SQL_AGENT.spec, AgentRequest(request="write me a poem"),
                                 model=model({"code": "", "out_of_scope": "A poem is not data-pipeline work."}))
    assert result.declined == "A poem is not data-pipeline work."
    checks = [e for e in seen if e["type"] == "checks"]
    assert [c["checks"] for c in checks] == [["declined_result_is_empty"]] and checks[0]["passed"]
    assert SQL_AGENT.output_files(result.output) == {}


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_declining_is_no_way_around_the_checks(anyio_backend):
    seen = []
    with listen(seen.append):
        result = await run_agent(SQL_AGENT.spec, AgentRequest(request="convert: SELECT 1"), model=model(
            {"code": "result = spark.sql('SELECT 1')", "out_of_scope": "too hard"},
            {"code": "result = spark.sql('SELECT 1')"}))
    assert result.declined is None
    first = next(e for e in seen if e["type"] == "checks")
    assert not first["passed"] and "declined_with_content" in first["issues"][0]


def test_a_normal_result_is_not_declined():
    assert SqlResult(sql="SELECT 1").out_of_scope is None
    assert load_agent("ssm-to-sql").output_files(SqlResult(sql="SELECT 1")) == {"output.sql": "SELECT 1"}


def test_a_declined_answer_may_keep_fields_at_their_defaults():
    from agents.outputs.answer import AnswerResult
    from agents.runtime.spec import declined_result_is_empty

    assert declined_result_is_empty(AnswerResult(answer="", out_of_scope="A poem is not a question about the documents."), None) == []
    assert [i.code for i in declined_result_is_empty(AnswerResult(answer="Here is a poem", out_of_scope="Not my job."), None)] == ["declined_with_content"]
    assert declined_result_is_empty(AnswerResult(answer="", answered=False, out_of_scope="Not my job."), None) == []
