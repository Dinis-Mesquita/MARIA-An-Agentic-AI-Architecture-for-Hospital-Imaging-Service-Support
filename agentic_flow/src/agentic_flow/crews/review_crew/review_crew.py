from crewai import Agent, Crew, Process, Task
from llm_config import make_llm
from pydantic import BaseModel, Field
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent
from typing import List
# If you want to run a snippet of code before or after the crew starts,
# you can use the @before_kickoff and @after_kickoff decorators
# https://docs.crewai.com/concepts/crews#example-crew-class-with-decorators
from crewai.tasks.task_output import TaskOutput
from typing import Literal

llm = make_llm()

class ReportIssue(BaseModel):
    location: str = Field(description="The section and field in the draft report tree, for example 'Findings > Brain > Hemorrhage'.")
    feedback: str = Field(
        description=(
            "What is wrong at that field and the short phrase that should "
            "replace it. The new phrase must differ from the current text. "
            "If the line already says that phrase, do not write an issue. "
            "Never say to replace a phrase with itself. The phrase is a few "
            "words from the diagnosis, never JSON, never the diagnosis object, "
            "and never tool output."
        )
    )


class ReportReview(BaseModel):
    assessment: Literal["pass", "fail"] = Field(
        description=(
            "fail when a blank states a fact that is not written in the "
            "diagnosis or the job description, when an input value or a "
            "textarea default is copied, when one option is written alone "
            "and the diagnosis does not state it, when a paragraph is split so a "
            "unit sits on its own line, or when a positive finding from the "
            "diagnosis is missing. _____ passes. _____ (default: preset) "
            "passes when that preset is an input or textarea preset. A "
            "choice written as every option separated by ' / ', with no "
            "default mark, passes. Label text and "
            "units kept on that line pass. pass only when every "
            "filled blank is taken from the diagnosis or the job description "
            "and each paragraph stays one line."
        )
    )
    issues: List[ReportIssue] = Field(
        default_factory=list,
        description=(
            "Empty when assessment is pass. On fail, one issue per broken field. "
            "An unsupported value must be replaced with _____ , _____ (default: preset), or the options separated by ' / ', so this list is not empty "
            "in that case."
        )
    )


class RecommendationIssue(BaseModel):
    location: str = Field(
        description="The exact sentence that states something its cited evidence does not contain."
    )
    feedback: str = Field(
        description=(
            "Name the claim the cited item does not state, or the reference_number "
            "of an applicable item that has no sentence. Say to drop the "
            "unsupported claim, or to add one sentence from that item's "
            "evidence ending with its reference_number. Do not invent a step "
            "the evidence does not state."
        )
    )


class RecommendationReview(BaseModel):
    assessment: Literal["pass", "fail"] = Field(
        description=(
            "fail when a sentence is not stated by the item it cites, when "
            "the bracket is missing or is not that item's reference_number, "
            "when the sentence renames the item's site, or when an item that "
            "states a treatment, outcome, caution, disposition, imaging point, "
            "or limitation has no sentence. One sentence is a fail when later "
            "items also state such a point. pass only when those points are "
            "written and each ends with the reference_number of the item that "
            "states it. A shorter restatement that keeps the item's numbers "
            "and limitation passes. A gloss the item does not state does not."
        )
    )
    issues: List[RecommendationIssue] = Field(
        default_factory=list,
        description=(
            "Empty when assessment is pass. On fail, one issue per sentence that "
            "contains a claim the cited evidence does not contain. If every claim "
            "is supported, leave this empty and set assessment to pass."
        )
    )


def _verdict_feedback(verdict) -> tuple[bool, str]:
    """Read the Review model the review task actually returns."""
    review = getattr(verdict, "pydantic", None)
    if review is None or getattr(review, "assessment", None) != "pass":
        issues = getattr(review, "issues", None) or []
        lines = [f"- [{issue.location}] {issue.feedback}" for issue in issues]
        feedback = "\n".join(lines) if lines else "Review failed with no specific issues."
        return False, feedback
    return True, ""


def _report_body(output: TaskOutput) -> str:
    """The draft report text, not the JSON wrapper around it."""
    parsed = getattr(output, "pydantic", None)
    text = getattr(parsed, "report", None)
    if isinstance(text, str) and text.strip():
        return text
    return output.raw or ""


def review_guardrail(report: TaskOutput, extra_context: dict | None = None):
    extra_context = extra_context or {}
    verdict = ReviewCrew().crew(mode="draft_report").kickoff(inputs={
        "report": _report_body(report),
        "diagnosis": extra_context.get("diagnosis") or "",
        "description": extra_context.get("description") or "",
    })

    passed, feedback = _verdict_feedback(verdict)
    if passed:
        return (True, report.raw)
    return (
        False,
        "Do not call list_templates or retrieve_template. "
        "Rewrite the previous draft report as markdown with no HTML tags, "
        "applying every issue below and leaving the rest unchanged.\n"
        f"Reviewer feedback:\n{feedback}\n\n"
        f"Previous draft report:\n{_report_body(report)}",
    )


def recommendation_review_guardrail(recommendation: TaskOutput, extra_context: dict | None = None):
    extra_context = extra_context or {}
    verdict = ReviewCrew().crew(mode="recommendation").kickoff(inputs={
        "justification": recommendation.raw,
        "information": extra_context.get("information"),
        "diagnosis": extra_context.get("diagnosis"),
    })

    passed, feedback = _verdict_feedback(verdict)
    if passed:
        return (True, recommendation.raw)
    return (
        False,
        "The recommendation failed review. Keep every sentence that was not "
        "flagged. Each sentence must use the words of the item it cites and "
        "end with that item's reference_number. Add a sentence for every "
        "applicable item the feedback says was missing.\n"
        f"Reviewer feedback:\n{feedback}\n\n"
        f"Previous attempt:\n{recommendation.raw}",
    )


@CrewBase
class ReviewCrew():
    

    agents: List[BaseAgent]
    tasks: List[Task]

    # Learn more about YAML configuration files here:
    # Agents: https://docs.crewai.com/concepts/agents#yaml-configuration-recommended
    # Tasks: https://docs.crewai.com/concepts/tasks#yaml-configuration-recommended
    
    # If you would like to add tools to your agents, you can learn more about it here:
    # https://docs.crewai.com/concepts/agents#agent-tools
    @agent
    def review_agent(self) -> Agent:
        return Agent(
            config=self.agents_config['review_agent'], # type: ignore[index]
            verbose=True,

            llm= llm,
            max_iter=10,
            #tools =[review_tool],
            #reasoning=True,  #chama LLM para ajudar a planear, ver com o costumizing prompts
            #max_reasoning_attempts=3

        )



    @task
    def draft_report_review_task(self) -> Task:
        return Task(
            config=self.tasks_config['draft_report_review_task'],  # type: ignore[index]
            agent=self.review_agent(),
            output_pydantic=ReportReview

        )

    @task
    def recommendation_review_task(self) -> Task:
        return Task(
            config=self.tasks_config['recommendation_review_task'],  # type: ignore[index]
            agent=self.review_agent(),
            output_pydantic=RecommendationReview

        )



    @crew
    def crew(self, mode="draft_report") -> Crew:
        task = (
            self.recommendation_review_task()
            if mode in {"recommendation", "explanation"}
            else self.draft_report_review_task()
        )
        
        # To learn how to add knowledge sources to your crew, check out the documentation:
        # https://docs.crewai.com/concepts/knowledge#what-is-knowledge

        return Crew(
            agents=self.agents, # Automatically created by the @agent decorator
            tasks=[task],
            process=Process.sequential,
            verbose=True,
            # process=Process.hierarchical, # In case you wanna use that instead https://docs.crewai.com/how-to/Hierarchical/
            #stream= False
        )
