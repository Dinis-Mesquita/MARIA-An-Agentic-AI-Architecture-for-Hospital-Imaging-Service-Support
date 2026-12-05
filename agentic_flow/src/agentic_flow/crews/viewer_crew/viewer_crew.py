from crewai import Agent, Crew, Process, Task
from llm_config import make_llm
from pydantic import BaseModel, Field
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent
from typing import List, Optional
# If you want to run a snippet of code before or after the crew starts,
# you can use the @before_kickoff and @after_kickoff decorators
# https://docs.crewai.com/concepts/crews#example-crew-class-with-decorators
#from tools.weasis_tool import MintExamLinkTool
from crewai_tools import MCPServerAdapter
from a2a_config import a2a_config
from mcp_client import mcp_server



llm = make_llm()


class Viewer(BaseModel):


    viewers: List[str] = Field(
        default_factory=list,
        description=(
            "List of Weasis viewer links for all matching studies. "
            "Must be an empty list if no matching studies are found. "
            "Never fabricate, guess, or use placeholder URLs."
        )
    )

    message: str = Field(
        description=(
            "Human-readable explanation of the result: if one or more viewer links are returned, "
            "briefly describe the matching studies. If no studies are found, clearly explain that "
            "no matching study was found and why, without inventing details."
        )
    )
 


    


@CrewBase
class ViewerCrew():
    
    
    mcp_server_params = [mcp_server("PACS_MCP")]

    #with MCPServerAdapter(mcp_server_params) as pacs_tools:
    #    print(f"Available tools: {[tool.name for tool in pacs_tools]}")  
        


    agents: List[BaseAgent]
    tasks: List[Task]

    # Learn more about YAML configuration files here:
    # Agents: https://docs.crewai.com/concepts/agents#yaml-configuration-recommended
    # Tasks: https://docs.crewai.com/concepts/tasks#yaml-configuration-recommended
    
    # If you would like to add tools to your agents, you can learn more about it here:
    # https://docs.crewai.com/concepts/agents#agent-tools
    @agent
    def viewer_agent(self) -> Agent:
        return Agent(
            config=self.agents_config['viewer_agent'], # type: ignore[index]
            verbose=True,

            llm= llm,
            max_iter=10,
            tools =self.get_mcp_tools("mint_exam_link"),
            a2a=a2a_config("VIEWER_A2A_PORT"),
            #tools =[MintExamLinkTool()],
            #reasoning=True,  #chama LLM para ajudar a planear, ver com o costumizing prompts
            #max_reasoning_attempts=3

        )



    @task
    def viewer_task(self) -> Task:
        return Task(
            config=self.tasks_config['viewer_task'],  # type: ignore[index]
            agent=self.viewer_agent(),
            output_pydantic=Viewer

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
