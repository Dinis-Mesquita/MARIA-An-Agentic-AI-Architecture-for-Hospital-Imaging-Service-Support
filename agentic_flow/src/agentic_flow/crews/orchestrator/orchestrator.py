from crewai import Agent, Crew, Process, Task
from llm_config import make_llm
from pydantic import BaseModel, Field
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent
from typing import List, Optional, Literal
# If you want to run a snippet of code before or after the crew starts,
# you can use the @before_kickoff and @after_kickoff decorators
# https://docs.crewai.com/concepts/crews#example-crew-class-with-decorators



llm = make_llm()
#- review_agent: Performs quality assurance on the draft report. Must be called after the draft report is made.
#- query_formulation_agent: Formulates a PACS query structure to search for relevant medical imaging studies. It cannot query PACS on its own, it can only be asked to formulate the PACS query.
#- Search for studies using identifiers (Patient ID, Patient Name, Study UID, Study Date, Modality, etc.). Useful to retrieve relevant information, such as study UID from pacient ID.
class Steps(BaseModel):
    assigned_agent: Literal[
        "query_agent",
        "vision_agent",
        "viewer_agent",
        "information_agent",
        "recommendation_agent",
        "draft_report_agent",
        "triage_agent",
    ]

    description: str = Field(description="What needs to be done? Be very detailed.")
    reason: str = Field(description="""
    One sentence stating which specific user-requested outcome this step satisfies
    (e.g., 'diagnosis', 'viewer link', 'draft report') and why this agent — not a
    restatement of the description.
""")
    
    

class Plan(BaseModel):
    steps: List[Steps] = Field(description="List of steps with assigned agents")

@CrewBase
class Orchestrator():
    """Orchestrator crew"""

    agents: List[BaseAgent]
    tasks: List[Task]

    # Learn more about YAML configuration files here:
    # Agents: https://docs.crewai.com/concepts/agents#yaml-configuration-recommended
    # Tasks: https://docs.crewai.com/concepts/tasks#yaml-configuration-recommended
    
    # If you would like to add tools to your agents, you can learn more about it here:
    # https://docs.crewai.com/concepts/agents#agent-tools
    @agent
    def orchestrator(self) -> Agent:
        return Agent(
            config=self.agents_config['orchestrator'], # type: ignore[index]
            verbose=True,

            llm= llm,
            max_iter=10,
            #tools =[vision_tool],
            #reasoning=True,  #chama LLM para ajudar a planear, ver com o costumizing prompts
            #max_reasoning_attempts=3

        )



    @task
    def orchestrator_task(self) -> Task:
        return Task(
            config=self.tasks_config['orchestrator_task'],  # type: ignore[index]
            agent=self.orchestrator(),
            output_pydantic=Plan,
            #human_input=True

        )



    @crew
    def crew(self) -> Crew:
        """Creates the Orchestrator crew"""
        # To learn how to add knowledge sources to your crew, check out the documentation:
        # https://docs.crewai.com/concepts/knowledge#what-is-knowledge

        return Crew(
            agents=self.agents, # Automatically created by the @agent decorator
            tasks=self.tasks, # Automatically created by the @task decorator
            process=Process.sequential,
            verbose=True,
            # process=Process.hierarchical, # In case you wanna use that instead https://docs.crewai.com/how-to/Hierarchical/
            #stream= True
        )


