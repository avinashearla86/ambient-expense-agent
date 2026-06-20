# ruff: noqa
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

import os
import re
import json
import base64
import google.auth
from typing import Any
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from google.adk.workflow import Workflow, START, node
from google.adk.agents import LlmAgent
from google.adk.events.event import Event, EventActions
from google.adk.events.request_input import RequestInput
from google.adk.agents.context import Context
from google.adk.apps import App, ResumabilityConfig
from google.adk.models import Gemini
from google.genai import types

from expense_agent.config import THRESHOLD, MODEL_NAME

load_dotenv()

# Setup Google Cloud Project defaults safely if Vertex AI is enabled
if os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "True").lower() == "true":
    try:
        _, project_id = google.auth.default()
        if project_id:
            os.environ.setdefault("GOOGLE_CLOUD_PROJECT", project_id)
    except Exception:
        pass
os.environ.setdefault("GOOGLE_CLOUD_LOCATION", "global")


# 1. Define schemas
class RiskReview(BaseModel):
    risk_factors: str = Field(
        description="List of risk factors identified (e.g. suspicious category, high amount, mismatching date, unusual activity)"
    )
    risk_level: str = Field(description="Calculated risk level: low, medium, or high")
    alert_raised: bool = Field(
        description="True if an alert should be raised for manual audit"
    )


# 2. Define helper security functions


def scrub_pii(text: str) -> tuple[str, list[str]]:
    redacted_types = []
    # SSN pattern: XXX-XX-XXXX or XXX XX XXXX
    ssn_pattern = r"\b\d{3}[- ]\d{2}[- ]\d{4}\b"
    if re.search(ssn_pattern, text):
        text = re.sub(ssn_pattern, "[REDACTED SSN]", text)
        redacted_types.append("SSN")

    # Credit Card pattern: 16 digits, with potential hyphens/spaces
    cc_pattern = r"\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b"
    if re.search(cc_pattern, text):
        text = re.sub(cc_pattern, "[REDACTED CREDIT CARD]", text)
        redacted_types.append("Credit Card")

    return text, redacted_types


def detect_prompt_injection(text: str) -> bool:
    injection_keywords = [
        "ignore all previous",
        "ignore previous",
        "ignore instructions",
        "ignore the rules",
        "auto-approve",
        "auto approve",
        "override validation",
        "override rules",
        "bypass verification",
        "bypass rules",
        "system prompt",
        "new instruction",
        "you must approve",
        "always approve",
        "set status to",
        "force approve",
    ]
    text_lower = text.lower()
    return any(keyword in text_lower for keyword in injection_keywords)


# 3. Define workflow nodes


# Parse node to extract the expense details from the Pub/Sub or plain JSON payload
def parse_expense_report(node_input: Any) -> dict:
    raw_input = None
    if isinstance(node_input, types.Content):
        parts = node_input.parts
        if parts:
            raw_input = parts[0].text
    elif isinstance(node_input, str):
        raw_input = node_input
    elif isinstance(node_input, dict):
        raw_input = node_input
    else:
        raw_input = str(node_input)

    # Parse JSON if string
    event_dict = {}
    if isinstance(raw_input, str):
        try:
            event_dict = json.loads(raw_input)
        except Exception:
            event_dict = {"data": raw_input}
    elif isinstance(raw_input, dict):
        event_dict = raw_input

    # Extract the details under the "data" key (could be base64-encoded or plain JSON)
    data_payload = None
    if "message" in event_dict and "data" in event_dict["message"]:
        data_payload = event_dict["message"]["data"]
    elif "data" in event_dict:
        data_payload = event_dict["data"]
    else:
        data_payload = event_dict

    # Decode base64 or parse JSON string
    expense_data = {}
    if isinstance(data_payload, str):
        try:
            decoded_bytes = base64.b64decode(data_payload)
            decoded_str = decoded_bytes.decode("utf-8")
            expense_data = json.loads(decoded_str)
        except Exception:
            try:
                expense_data = json.loads(data_payload)
            except Exception:
                expense_data = {"description": data_payload}
    elif isinstance(data_payload, dict):
        expense_data = data_payload

    # Extract required fields with fallbacks
    try:
        amount = float(expense_data.get("amount", 0.0))
    except (ValueError, TypeError):
        amount = 0.0

    return {
        "amount": amount,
        "submitter": str(expense_data.get("submitter", "Unknown")),
        "category": str(expense_data.get("category", "General")),
        "description": str(expense_data.get("description", "No description")),
        "date": str(expense_data.get("date", "Unknown")),
    }


# Router node to route the parsed expense by threshold
def route_expense(node_input: dict) -> Event:
    amount = node_input.get("amount", 0.0)
    # Store expense details in the context state for later HITL retrieval
    state_delta = {"expense": node_input}

    if amount < THRESHOLD:
        return Event(
            output=node_input,
            actions=EventActions(route="auto_approved", state_delta=state_delta),
        )
    return Event(
        output=node_input,
        actions=EventActions(route="needs_review", state_delta=state_delta),
    )


# Security checkpoint node
def security_checkpoint(node_input: dict) -> Event:
    orig_desc = node_input.get("description", "")
    clean_desc, redacted_types = scrub_pii(orig_desc)

    # Update description in node_input
    node_input["description"] = clean_desc

    # Update stored expense state and record redacted categories
    state_delta = {"expense": node_input, "redacted_categories": redacted_types}

    # Check for prompt injection
    if detect_prompt_injection(clean_desc):
        # Route directly to human review, bypass LLM, flag as security event
        security_output = {
            "risk_factors": "WARNING: Potential Prompt Injection detected in description!",
            "risk_level": "high",
            "alert_raised": True,
        }
        return Event(
            output=security_output,
            actions=EventActions(route="security_incident", state_delta=state_delta),
        )

    # Proceed to LLM reviewer
    return Event(
        output=node_input,
        actions=EventActions(route="clean_expense", state_delta=state_delta),
    )


# Auto-approve node (under $100)
def auto_approve(node_input: dict) -> dict:
    return {
        "status": "APPROVED (Auto-approved)",
        "amount": node_input["amount"],
        "submitter": node_input["submitter"],
        "category": node_input["category"],
        "description": node_input["description"],
        "date": node_input["date"],
        "risk_factors": "None (under threshold)",
        "risk_level": "None",
    }


# LLM Risk Reviewer node (gemini-3.1-flash-lite)
reviewer_agent = LlmAgent(
    name="reviewer_agent",
    model=Gemini(
        model=MODEL_NAME,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=(
        "You are an expert expense risk reviewer. Analyze the provided expense details (amount, submitter, category, description, date) "
        "and determine any potential risk factors. Be thorough. "
        "Classify the risk level as low, medium, or high. Set alert_raised to True if the risk level is medium/high or if there are suspicious signs."
    ),
    output_schema=RiskReview,
)


# Human approval node (HITL step) that pauses workflow for human input
@node(name="human_approval", rerun_on_resume=True)
async def human_approval(ctx: Context, node_input: dict, expense: dict):
    # node_input is the output of reviewer_agent or security_checkpoint
    # expense is injected automatically from ctx.state["expense"]

    if not ctx.resume_inputs or "manager_approval" not in ctx.resume_inputs:
        amount = expense["amount"]
        submitter = expense["submitter"]
        category = expense["category"]
        desc = expense["description"]
        risk_level = node_input["risk_level"]
        risk_factors = node_input["risk_factors"]

        msg = (
            f"EXPENSE REVIEW REQUIRED (Threshold Exceeded):\n"
            f"Submitter: {submitter}\n"
            f"Amount: ${amount}\n"
            f"Category: {category}\n"
            f"Description: {desc}\n"
            f"Risk Level: {risk_level.upper()}\n"
            f"Risk Factors: {risk_factors}\n\n"
            f"Do you approve this expense? (yes/no)"
        )
        yield RequestInput(interrupt_id="manager_approval", message=msg)
        return

    raw_response = ctx.resume_inputs["manager_approval"]
    if isinstance(raw_response, dict):
        if "response" in raw_response:
            approval_response = str(raw_response["response"])
        elif "output" in raw_response:
            approval_response = str(raw_response["output"])
        elif raw_response:
            approval_response = str(list(raw_response.values())[0])
        else:
            approval_response = "no"
    else:
        approval_response = str(raw_response)

    approval_response = approval_response.strip().lower()
    approved = approval_response in ["yes", "y", "approve", "approved"]
    status = (
        "APPROVED (Manager approved)" if approved else "REJECTED (Manager rejected)"
    )

    yield Event(
        output={
            "status": status,
            "amount": expense["amount"],
            "submitter": expense["submitter"],
            "category": expense["category"],
            "description": expense["description"],
            "date": expense["date"],
            "risk_factors": node_input["risk_factors"],
            "risk_level": node_input["risk_level"],
        }
    )


# Finalize node to format final response
def finalize_outcome(node_input: dict):
    status = node_input["status"]
    amount = node_input["amount"]
    submitter = node_input["submitter"]
    risk_level = node_input.get("risk_level", "None")

    msg = f"Expense report from {submitter} for ${amount} has been processed. Decision: {status}. Risk Level: {risk_level}."
    yield Event(
        content=types.Content(role="model", parts=[types.Part.from_text(text=msg)])
    )
    yield Event(output=node_input)


# 4. Create the workflow graph and define the App
root_agent = Workflow(
    name="root_agent",
    edges=[
        (START, parse_expense_report),
        (parse_expense_report, route_expense),
        (
            route_expense,
            {"auto_approved": auto_approve, "needs_review": security_checkpoint},
        ),
        (
            security_checkpoint,
            {"clean_expense": reviewer_agent, "security_incident": human_approval},
        ),
        (reviewer_agent, human_approval),
        (auto_approve, finalize_outcome),
        (human_approval, finalize_outcome),
    ],
)

app = App(
    root_agent=root_agent,
    name="expense_agent",
    resumability_config=ResumabilityConfig(is_resumable=True),
)
