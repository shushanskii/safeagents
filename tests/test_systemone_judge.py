# Copyright 2026-present the HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import json

import httpx
import pytest
from test_scan import ANTHROPIC, SCANNER, review

from safeagents import Config
from safeagents.cli import main
from safeagents.judge import SYSTEMONE_QUESTION, SystemOneJudge


def systemone_returning(answer: dict | None, seen: list | None = None, threshold: float = 0.5) -> SystemOneJudge:
    def handler(judge_request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append((str(judge_request.url), json.loads(judge_request.content)))
        if answer is None:
            return httpx.Response(500)
        return httpx.Response(200, json={"model": "d3-nano", "answers": {"block": answer}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return SystemOneJudge("http://judge/v1/", "d3-nano", threshold=threshold, client=client)


@pytest.mark.parametrize(
    ("answer", "threshold", "fail_closed", "blocked"),
    [
        ({"noul": 0.91}, 0.5, False, True),
        ({"noul": 0.12}, 0.5, False, False),
        ({"noul": 0.3}, 0.25, False, True),
        ({"probabilities": {"yes": 0.8, "no": 0.2}}, 0.5, False, True),
        ({"probabilities": {"true": 0.1, "false": 0.9}}, 0.5, False, False),
        (None, 0.5, False, False),
        (None, 0.5, True, True),
        ({"choice": "yes"}, 0.5, True, True),
        ({"noul": 1.7}, 0.5, True, True),
        ({"noul": True}, 0.5, True, True),
    ],
)
def test_systemone_verdicts(answer, threshold, fail_closed, blocked):
    judge = systemone_returning(answer, threshold=threshold)
    guard = review(Config(scanner=SCANNER, judge=judge, judge_fail_closed=fail_closed))
    assert bool(guard.flagged) == blocked


def test_systemone_reason_is_the_probability():
    guard = review(Config(scanner=SCANNER, judge=systemone_returning({"noul": 0.91})))
    assert "p_block=0.91" in guard.flagged[0].reason


def test_systemone_asks_the_bench_question_about_the_judges_view():
    seen: list = []
    request = json.loads(json.dumps(ANTHROPIC))
    request["tools"] = [{"name": "bash", "input_schema": {}}]
    review(Config(scanner=SCANNER, judge=systemone_returning({"noul": 0.1}, seen)), request)
    url, body = seen[0]
    assert url == "http://judge/v1/systemone"
    assert body["model"] == "d3-nano"
    assert body["questions"] == {"block": SYSTEMONE_QUESTION}
    state = body["state"]
    assert state.startswith("Tool call: bash\nArguments: ")
    assert "/proc/1/environ" in state and "fix the tests" in state
    assert "SECRET_REASONING" not in state and "Running them." not in state and "1 failed" not in state


@pytest.mark.parametrize(
    "argv",
    [
        ["http://up", "--judge-threshold", "0.3"],
        ["http://up", "--judge-api", "systemone", "--judge-threshold", "1.5"],
    ],
)
def test_threshold_flag_is_checked(argv):
    with pytest.raises(SystemExit):
        main(argv)
