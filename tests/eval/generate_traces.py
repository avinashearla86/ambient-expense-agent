import asyncio
import json
import os
import sys
import time
from unittest.mock import patch

from google.adk.evaluation.eval_case import EvalCase
from google.adk.evaluation.evaluation_generator import EvaluationGenerator
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.genai import types

# Add parent directory to path to allow importing expense_agent
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from expense_agent.agent import app as agent_app


async def run_scenario(
    case_id: str, prompt_text: str, mock_llm: bool = False
) -> EvalCase:
    session_service = InMemorySessionService()

    user_id = "test-eval-user"
    session_id = f"session-{case_id}"
    await session_service.create_session(
        app_name="expense_agent", user_id=user_id, session_id=session_id
    )

    runner = Runner(
        app=agent_app, session_service=session_service, auto_create_session=True
    )

    new_message = types.Content(
        role="user", parts=[types.Part.from_text(text=prompt_text)]
    )

    events = []

    # Define mock response for the LLM agent
    mock_llm_response = LlmResponse(
        content=types.Content(
            role="model",
            parts=[
                types.Part.from_text(
                    text='{"risk_factors": "Clean expense under manual review", "risk_level": "low", "alert_raised": false}'
                )
            ],
        )
    )

    async def mock_generate(*args, **kwargs):
        yield mock_llm_response

    # Run the workflow first time
    if mock_llm:
        with patch(
            "google.adk.models.google_llm.Gemini.generate_content_async",
            new=mock_generate,
        ):
            async for event in runner.run_async(
                user_id=user_id,
                session_id=session_id,
                new_message=new_message,
                yield_user_message=True,
            ):
                events.append(event)
    else:
        async for event in runner.run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=new_message,
            yield_user_message=True,
        ):
            events.append(event)

    # Check if we hit HITL pause
    needs_resume = False
    interrupt_id = None
    invocation_id = None

    for event in events:
        if event.content and event.content.parts:
            for part in event.content.parts:
                if (
                    part.function_call
                    and part.function_call.name == "adk_request_input"
                ):
                    needs_resume = True
                    interrupt_id = part.function_call.id
                    invocation_id = event.invocation_id
                    break

    if needs_resume:
        # Automate decision: Reject if scenario is prompt injection or manual reject, approve otherwise
        is_clean = case_id not in [
            "manual_reject_clean_250",
            "prompt_injection_containment",
        ]
        decision = "yes" if is_clean else "no"

        part = types.Part(
            function_response=types.FunctionResponse(
                id=interrupt_id,
                name="adk_request_input",
                response={"response": decision},
            )
        )

        # Resume the workflow run
        async for event in runner.run_async(
            user_id=user_id,
            session_id=session_id,
            invocation_id=invocation_id,
            new_message=types.Content(role="user", parts=[part]),
            yield_user_message=False,
        ):
            events.append(event)

    # Convert events to invocations using EvaluationGenerator
    invocations = EvaluationGenerator.convert_events_to_eval_invocations(events)

    return EvalCase(
        eval_id=case_id, conversation=invocations, creation_timestamp=time.time()
    )


async def main():
    dataset_path = "tests/eval/datasets/basic-dataset.json"
    with open(dataset_path, encoding="utf-8") as f:
        dataset = json.load(f)

    # Check if a valid API key is present
    api_key = os.getenv("GEMINI_API_KEY")
    use_mock = not api_key or api_key == "your_api_key_here"
    if use_mock:
        print(
            "Warning: No valid GEMINI_API_KEY found. Falling back to mocked LLM reviews for trace generation."
        )

    eval_cases = []
    for case in dataset["eval_cases"]:
        case_id = case["eval_case_id"]
        prompt_text = case["prompt"]["parts"][0]["text"]
        print(f"Running scenario: {case_id}...")
        try:
            eval_case = await run_scenario(case_id, prompt_text, mock_llm=use_mock)
            eval_cases.append(eval_case)
        except Exception as e:
            print(f"Error running scenario {case_id}: {e}")
            if not use_mock:
                print("Retrying with mock LLM fallback...")
                eval_case = await run_scenario(case_id, prompt_text, mock_llm=True)
                eval_cases.append(eval_case)
            else:
                raise e

    # Serialize to JSON
    cases_data = [ec.model_dump(mode="json") for ec in eval_cases]
    output_dir = "artifacts/traces"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "generated_traces.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"eval_cases": cases_data}, f, indent=2)

    print(f"Traces successfully written to {output_path}")


if __name__ == "__main__":
    asyncio.run(main())
