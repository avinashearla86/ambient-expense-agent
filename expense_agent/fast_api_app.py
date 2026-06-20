# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import logging
import os
import uuid

from fastapi import FastAPI, HTTPException
from google.adk.cli.fast_api import get_fast_api_app
from google.adk.runners import Runner
from google.adk.sessions.sqlite_session_service import SqliteSessionService
from google.genai import types
from pydantic import BaseModel, Field

from expense_agent.agent import app as agent_app
from expense_agent.app_utils.telemetry import setup_telemetry
from expense_agent.app_utils.typing import Feedback

# 1. Setup standard logging for console logs
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("expense_agent")

setup_telemetry()

allow_origins = (
    os.getenv("ALLOW_ORIGINS", "").split(",") if os.getenv("ALLOW_ORIGINS") else None
)

# Artifact bucket for ADK (created by Terraform, passed via env var)
logs_bucket_name = os.environ.get("LOGS_BUCKET_NAME")
artifact_service_uri = f"gs://{logs_bucket_name}" if logs_bucket_name else None

AGENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Configure shared SQLite database for session persistence
db_path = os.path.join(AGENT_DIR, "sessions.db")
db_path_normalized = db_path.replace("\\", "/")
session_service_uri = f"sqlite:///{db_path_normalized}"

# Instantiate SqliteSessionService to be used by the custom Pub/Sub route
session_service = SqliteSessionService(db_path)

# Initialize standard ADK FastAPI app with otel_to_cloud=False
app: FastAPI = get_fast_api_app(
    agents_dir=AGENT_DIR,
    web=True,
    artifact_service_uri=artifact_service_uri,
    allow_origins=allow_origins,
    session_service_uri=session_service_uri,
    otel_to_cloud=False,  # Disable cloud telemetry exports
)
app.title = "ambient-expense-agent"
app.description = "API for interacting with the Agent ambient-expense-agent"


# 2. Define Pydantic Models for Pub/Sub Request validation
class PubSubMessage(BaseModel):
    data: str | None = Field(default=None, description="Base64-encoded message data.")
    attributes: dict[str, str] | None = Field(
        default=None, description="Message attributes."
    )
    messageId: str | None = Field(default=None, description="Pub/Sub message ID.")
    publishTime: str | None = Field(default=None, description="Publish timestamp.")


class PubSubTriggerRequest(BaseModel):
    message: PubSubMessage
    subscription: str | None = Field(
        default=None,
        description="Full subscription name (e.g. projects/p/subscriptions/s).",
    )


# 3. Create Custom Pub/Sub Event-Driven Endpoints
async def handle_pubsub_payload(req: PubSubTriggerRequest) -> dict:
    subscription = req.subscription or "projects/local/subscriptions/expense-sub"

    # Gotcha handling: Normalize fully-qualified subscription path down to a short name
    short_name = subscription.split("/")[-1] if subscription else "expense-sub"

    logger.info(
        "Received Pub/Sub message: subscription=%s (normalized to: %s), messageId=%s",
        subscription,
        short_name,
        req.message.messageId,
    )

    # Feed the entire raw payload as a JSON string to the runner.
    # The workflow's parse_expense_report node is designed to parse the outer JSON structure
    # and decode the base64-encoded data automatically.
    message_text = json.dumps(req.model_dump())
    new_message = types.Content(
        role="user", parts=[types.Part.from_text(text=message_text)]
    )

    # Generate a unique session ID for this Pub/Sub trigger execution run
    session_id = str(uuid.uuid4())

    try:
        # Pre-create the session in the shared SQLite database
        await session_service.create_session(
            app_name="expense_agent", user_id=short_name, session_id=session_id
        )

        # Initialize the Runner with the shared SqliteSessionService
        runner = Runner(
            app=agent_app, session_service=session_service, auto_create_session=True
        )

        logger.info(
            "Executing workflow for session %s (user: %s)", session_id, short_name
        )

        # Run the workflow to completion (or until it hits a HITL pause)
        events = []
        async for event in runner.run_async(
            user_id=short_name, session_id=session_id, new_message=new_message
        ):
            events.append(event)
            logger.info("Workflow event: %s", event)

        return {"status": "success", "session_id": session_id}

    except Exception as e:
        logger.exception("Error running Pub/Sub event-driven workflow")
        raise HTTPException(
            status_code=500, detail=f"Agent workflow execution failed: {e}"
        ) from e


@app.post("/pubsub")
async def trigger_pubsub_custom(req: PubSubTriggerRequest):
    """Processes a Pub/Sub message delivered via POST on /pubsub."""
    return await handle_pubsub_payload(req)


@app.post("/")
async def trigger_pubsub_root(req: PubSubTriggerRequest):
    """Processes a Pub/Sub message delivered via POST on the root path (/)."""
    return await handle_pubsub_payload(req)


@app.post("/feedback")
def collect_feedback(feedback: Feedback) -> dict[str, str]:
    """Collect and log feedback."""
    logger.info("Feedback received: %s", feedback.model_dump())
    return {"status": "success"}


# Main execution
if __name__ == "__main__":
    import uvicorn

    # Stand up local web service serving on port 8080
    uvicorn.run(app, host="0.0.0.0", port=8080)
