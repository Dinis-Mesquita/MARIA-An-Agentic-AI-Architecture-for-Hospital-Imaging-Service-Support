from crewai import Agent, Crew, Process, Task
from llm_config import make_llm
from pydantic import BaseModel, Field
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent
from typing import List, Literal
from a2a_config import a2a_config
from mcp_client import mcp_server


llm = make_llm()

class Triage(BaseModel):
    reasoning: str = Field(
        description="Written first. The findings from the diagnosis, the emergency management recommendation, and get_patient_history that bear on urgency. Only those sources. No urgency label in this field."
    )
    urgency_level: Literal["emergent", "urgent", "routine", "non-urgent"] = Field(
        description="Assigned only after reasoning is written, and only from the findings listed there."
    )

    # AI Act (Regulation (EU) 2024/1689), transparency rules: a person must be
    # told they are dealing with an AI system, and AI-generated content must
    # be identifiable and labelled.
    # https://digital-strategy.ec.europa.eu/en/policies/regulatory-framework-ai
    #disclaimer: Literal[
    #    "AI-generated triage suggestion (EU AI Act transparency notice). "
    #    "This output was produced by an artificial intelligence system, not by a clinician, "
    #    "and is not a medical diagnosis or a clinical decision. "
    #    "It requires review and confirmation by a qualified clinician before any action is taken on it."
    #] = Field(
    #    description=(
    #        "Mandatory transparency notice. Must be reproduced exactly as written: "
    #        "it discloses that this output is AI-generated, as required by the "
    #        "transparency rules of the EU AI Act (Regulation (EU) 2024/1689)."
    #    )
    #)
    


@CrewBase
class TriageCrew():

    mcp_server_params = [mcp_server("INFORMATION_MCP")]

    agents: List[BaseAgent]
    tasks: List[Task]

    # Learn more about YAML configuration files here:
    # Agents: https://docs.crewai.com/concepts/agents#yaml-configuration-recommended
    # Tasks: https://docs.crewai.com/concepts/tasks#yaml-configuration-recommended
    
    # If you would like to add tools to your agents, you can learn more about it here:
    # https://docs.crewai.com/concepts/agents#agent-tools
    @agent
    def triage_agent(self) -> Agent:
        return Agent(
            config=self.agents_config['triage_agent'], # type: ignore[index]
            verbose=True,

            llm= llm,
            max_iter=10,
            tools=self.get_mcp_tools("get_patient_history", "record_finding"),
            a2a=a2a_config("TRIAGE_A2A_PORT"),
            #reasoning=True,  #chama LLM para ajudar a planear, ver com o costumizing prompts
            #max_reasoning_attempts=3

        )



    @task
    def triage_task(self) -> Task:
        return Task(
            config=self.tasks_config['triage_task'],  # type: ignore[index]
            agent=self.triage_agent(),
            output_pydantic=Triage

        )



    @crew
    def crew(self) -> Crew:
        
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
