import json
import re

from crewai import Agent, Crew, Process, Task
from llm_config import make_llm
from pydantic import BaseModel, ConfigDict, Field, create_model
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent
from typing import List
# If you want to run a snippet of code before or after the crew starts,
# you can use the @before_kickoff and @after_kickoff decorators
# https://docs.crewai.com/concepts/crews#example-crew-class-with-decorators



llm = make_llm()


class Goal(BaseModel):
    goal: str = Field(
        description=(
            "A single, clear, and unambiguous statement describing what the user wants to accomplish. "
            "It should be rewritten for clarity if necessary, while preserving the original intent, "
            "and should be understandable to downstream AI agents without additional context."
        )
    )
    
class FinalResponse(BaseModel):
    """
    One block per kind of result the flow can produce. Leave a field empty
    when that kind of content is not in the context. Headings and separators
    are added when the response is rendered, so the fields are body text only.
    """
    study_details: str | None = Field(
        default=None,
        description=(
            "Study metadata only, as one table (| Field | Value |). Rows may "
            "be Study Instance UID, Patient ID, Patient name, Study date, "
            "Modality, Series Instance UID, Number of instances, Sampled file, "
            "Body part, Patient age, Patient sex, Study description, and "
            "Series description. Copy a "
            "row only from query_agent or from vision_agent dicom_metadata, "
            "and only when that value is present. Omit null, empty, and "
            "missing values. Never write 0, a percentage, or a date that "
            "the source does not state. Do not copy the vision diagnosis: "
            "no probabilities, hemorrhage signal, subtypes, conclusions, "
            "GradCAM, model names, request ids, file paths, or structured "
            "draft report. No viewer link in this field. Empty when no metadata "
            "value was provided."
        ),
    )

    viewer_link: str | None = Field(
        default=None,
        description=(
            "Only the viewer URI from viewer_agent, written as "
            "[View study](URI). Leave this empty when viewer_agent is not "
            "in the context, or when its result contains no URI. Copy that "
            "URI exactly. Never build a URL from a study UID, never use an "
            "article URL or a DOI, and never use a placeholder. Never use an article URL as a viewer link. "
            "Empty when viewer_agent is not in the context."
        ),
    )
    findings: str | None = Field(
        default=None,
        description=(
            "The vision_agent diagnosis only. Empty when vision_agent is not "
            "in the context. Do not invent a finding, a subtype, or a "
            "probability. When several structured values were returned, write "
            "them as a Markdown table (| Finding | Value |): hemorrhage "
            "signal, positive subtypes, each probability, the conclusion, "
            "and the limitations, using the labels the diagnosis uses. "
            "Follow the table with a brief, literal restatement of what was "
            "found, with no added interpretation. Show every probability as "
            "a percentage: multiply the exact original decimal by 100, then "
            "round only that percentage to two decimal places. Move the "
            "decimal point two places to the right. Do not estimate this, "
            "including scientific notation (2.62206185652758e-07 x 100 = "
            "0.0000262206185652758, which rounds to 0.00%, not 0.00026%). "
            "A rounded value of 0.00% is still written as 0.00%. Do not copy "
            "GradCAM paths, request ids, model names, or file paths."
        ),
    )
    triage: str | None = Field(
        default=None,
        description=(
            "Urgency and reasoning copied from triage_agent only. Empty when "
            "triage_agent is not in the context. Do not decide urgency yourself."
        ),
    )
    recommendation: str | None = Field(
        default=None,
        description=(
            "The recommendation_agent text copied as that agent wrote it. "
            "Empty when recommendation_agent is not in the context. Do not "
            "rewrite it, do not add a reference list, and do not write a "
            "recommendation yourself."
        ),
    )
    references: str | None = Field(
        default=None,
        description=(
            "The literature section: reference lines only, copied from "
            "information_agent. Empty when information_agent is not in the "
            "context. Not the recommendation text. Do not invent a title, "
            "DOI, or URL. Format [n] [Article Title](URL)."
        ),
    )
    report: str | None = Field(
        default=None,
        description=(
            "The draft_report_agent draft report copied unchanged. Empty when "
            "draft_report_agent is not in the context. Do not write a draft report, "
            "fill a blank, or add a finding."
        ),
    )

    def to_markdown(self) -> str:
        def body(value: str | None) -> str | None:
            if not value or not str(value).strip():
                return None
            text = str(value).strip()
            if text.lower() in {"none", "null", "n/a", "not available"}:
                return None
            return text

        study = body(self.study_details)
        viewer = body(self.viewer_link)
        findings = body(self.findings)
        triage = body(self.triage)
        recommendation = body(self.recommendation)
        references = body(self.references)
        report = body(self.report)

        blocks: list[str] = []
        if study or viewer:
            parts = [p for p in (study, viewer) if p]
            blocks.append("## Study\n\n" + "\n\n".join(parts))
        if findings:
            blocks.append("## Findings\n\n" + findings)
        if triage:
            blocks.append("## Triage\n\n" + triage)
        if recommendation:
            blocks.append("## Recommendation\n\n" + recommendation)
        if references:
            blocks.append("## Literature\n\n" + references)
        if report:
            # A single newline is collapsed by markdown. Two spaces before
            # the break keep each draft report line on its own line.
            vertical = "  \n".join(report.splitlines())
            blocks.append("## Draft report\n\n" + vertical)
        return "\n\n---\n\n".join(blocks)


# Matches the execution-log entry, whether it arrives as JSON or as a Python repr.
_AGENT_RAN = re.compile(
    r"""['"]agent['"]\s*:\s*['"]"""
    r"(query_agent|retrieval_agent|vision_agent|viewer_agent|information_agent|"
    r"recommendation_agent|explanation_agent|draft_report_agent|report_agent|medical_notes_agent|triage_agent)"
    r"""['"]"""
)


def agents_that_ran(context) -> set[str]:
    """Agent ids present in the execution log."""
    if not isinstance(context, str):
        try:
            context = json.dumps(context, ensure_ascii=False, default=str)
        except Exception:
            context = str(context)
    found = set(_AGENT_RAN.findall(context))
    if "retrieval_agent" in found:
        found.add("query_agent")
    if "explanation_agent" in found:
        found.add("recommendation_agent")
    return found


def response_field_names(context) -> list[str]:
    """Pydantic fields to show, one per agent that actually ran."""
    ran = agents_that_ran(context)
    names: list[str] = []
    if ran & {"query_agent", "vision_agent"}:
        names.append("study_details")
    if "viewer_agent" in ran:
        names.append("viewer_link")
    if "vision_agent" in ran:
        names.append("findings")
    if "triage_agent" in ran:
        names.append("triage")
    if "recommendation_agent" in ran:
        names.append("recommendation")
    if "information_agent" in ran:
        names.append("references")
    if ran & {"draft_report_agent", "report_agent", "medical_notes_agent"}:
        names.append("report")
    return names


class _ShownResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    def to_markdown(self) -> str:
        data = {name: getattr(self, name, None) for name in FinalResponse.model_fields}
        return FinalResponse.model_validate(data).to_markdown()


def present_response_model(context) -> type[BaseModel]:
    """FinalResponse reduced to the fields whose agents ran."""
    definitions = {}
    for name in response_field_names(context):
        source = FinalResponse.model_fields[name]
        definitions[name] = (
            str | None,
            Field(default=None, description=source.description),
        )
    return create_model(
        "FinalResponse",
        __config__=ConfigDict(extra="ignore"),
        __base__=_ShownResponse,
        **definitions,
    )


@CrewBase
class InterfaceCrew():
    

    agents: List[BaseAgent]
    tasks: List[Task]

    # Learn more about YAML configuration files here:
    # Agents: https://docs.crewai.com/concepts/agents#yaml-configuration-recommended
    # Tasks: https://docs.crewai.com/concepts/tasks#yaml-configuration-recommended
    
    # If you would like to add tools to your agents, you can learn more about it here:
    # https://docs.crewai.com/concepts/agents#agent-tools
    @agent
    def interface_agent(self) -> Agent:
        return Agent(
            config=self.agents_config['interface_agent'], # type: ignore[index]
            verbose=True,

            llm= llm,
            max_iter=10,
            #tools =[vision_tool],
            #reasoning=True,  #chama LLM para ajudar a planear, ver com o costumizing prompts
            #max_reasoning_attempts=3

        )



    @task
    def initial_interface_task(self) -> Task:
        return Task(
            config=self.tasks_config['initial_interface_task'],  # type: ignore[index]
            agent=self.interface_agent(),
            output_pydantic=Goal

        )

    @task
    def final_interface_task(self, context=None) -> Task:
        model = FinalResponse if context is None else present_response_model(context)
        return Task(
            config=self.tasks_config['final_interface_task'],  # type: ignore[index]
            agent=self.interface_agent(),
            output_pydantic=model

        )


    @crew
    def crew(self, mode, context=None) -> Crew:  # no @crew decorator
        task = self.initial_interface_task() if mode == "initial" else self.final_interface_task(context)

        # To learn how to add knowledge sources to your crew, check out the documentation:
        # https://docs.crewai.com/concepts/knowledge#what-is-knowledge

        return Crew(
            agents=self.agents, # Automatically created by the @agent decorator
            tasks=[task], # Automatically created by the @task decorator
            process=Process.sequential,
            verbose=True,
            # process=Process.hierarchical, # In case you wanna use that instead https://docs.crewai.com/how-to/Hierarchical/
            #stream= True
        )
