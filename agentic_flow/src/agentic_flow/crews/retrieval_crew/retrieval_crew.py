from crewai import Agent, Crew, Process, Task
from llm_config import make_llm
from pydantic import BaseModel, Field
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent
from typing import List
# If you want to run a snippet of code before or after the crew starts,
# you can use the @before_kickoff and @after_kickoff decorators
# https://docs.crewai.com/concepts/crews#example-crew-class-with-decorators
#from tools.pacs_tool import SearchStudyTool
#from tools.download_studies_tool import DownloadStudiesTool
from crewai_tools import MCPServerAdapter
from a2a_config import a2a_config
from mcp_client import mcp_server
from typing import Any

llm = make_llm()

class PACSQueryResult(BaseModel):
    #study_uid: str = Field(description="StudyInstanceUID of the matched study")
    output: dict[str, Any] = Field(description="The tool's full output for this study, unchanged and unrenamed")

class PACS_query(BaseModel):
    query: str = Field(description="The query made to the PACS, as filters actually used")
    results: list[PACSQueryResult] = Field(
        default_factory=list,
        description="One entry per matched study. Empty if no studies matched."
    )


@CrewBase
class RetrievalCrew():
    
    mcp_server_params = [mcp_server("PACS_MCP")]
    with MCPServerAdapter(mcp_server_params) as pacs_tools:
        print(f"Available tools: {[tool.name for tool in pacs_tools]}")

    agents: List[BaseAgent]
    tasks: List[Task]

    # Learn more about YAML configuration files here:
    # Agents: https://docs.crewai.com/concepts/agents#yaml-configuration-recommended
    # Tasks: https://docs.crewai.com/concepts/tasks#yaml-configuration-recommended
    
    # If you would like to add tools to your agents, you can learn more about it here:
    # https://docs.crewai.com/concepts/agents#agent-tools
    @agent
    def retrieval_agent(self) -> Agent:
        return Agent(
            config=self.agents_config['query_agent'], # type: ignore[index]
            verbose=True,

            llm= llm,
            max_iter=10,
            tools =self.get_mcp_tools("pacs_query_tool"),
            a2a=a2a_config("RETRIEVAL_A2A_PORT"),
            #tools =[ SearchStudyTool(), DownloadStudiesTool()],
            #reasoning=True,  #chama LLM para ajudar a planear, ver com o costumizing prompts
            #max_reasoning_attempts=3 
        )



    @task
    def retrieval_task(self) -> Task:
        return Task(
            config=self.tasks_config['retrieval_task'],  # type: ignore[index]
            agent=self.retrieval_agent(),
            output_pydantic=PACS_query,
            #human_input=True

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
