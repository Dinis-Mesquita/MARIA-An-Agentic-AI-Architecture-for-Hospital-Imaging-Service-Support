from crewai import Agent, Crew, Process, Task
from llm_config import make_llm
from pydantic import BaseModel, Field
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent
from typing import List
# If you want to run a snippet of code before or after the crew starts,
# you can use the @before_kickoff and @after_kickoff decorators
# https://docs.crewai.com/concepts/crews#example-crew-class-with-decorators
#from tools.metadata_retrieval_tool import DicomMetadataTool
#from tools.test_tools.hg_vision import HeadCTTriageTool
#from crews.review_crew.review_crew import ReviewCrew, review_guardrail
#from tools.head_ct_tool.head_ct_vision_tool import HeadCTVisionTool
from crewai_tools import MCPServerAdapter
from a2a_config import a2a_config
from mcp_client import mcp_server
#DicomMetadataTool = DicomMetadataTool()
#HeadCTVisionTool = HeadCTVisionTool()
from typing import Any

llm = make_llm()






class ToolFinding(BaseModel):
    tool_name: str = Field(
        description="Name of the vision MCP tool invoked"
    )
    tool_reasoning: str = Field(
        description="Why this tool was invoked for this task"
    )
    study_uid: str = Field(
        description="StudyInstanceUID this tool applies to"
    )
    tool_output: dict[str, Any] | list[dict[str, Any]] = Field(
        description="The tool's full output, unchanged and unrenamed from what the tool returned"
    )

class Diagnosis(BaseModel):
    tool_results: list[ToolFinding] = Field(
        default_factory=list,
        description="One entry per vision tool call made (e.g. dicom_metadata, m0009_1). Empty if no vision tool was needed for this task."
    )


    
#result_as_answer=True

@CrewBase
class VisionCrew():
    

    mcp_server_params = [mcp_server("VISION_MCP")]

    agents: List[BaseAgent]
    tasks: List[Task]

    

    # Learn more about YAML configuration files here:
    # Agents: https://docs.crewai.com/concepts/agents#yaml-configuration-recommended
    # Tasks: https://docs.crewai.com/concepts/tasks#yaml-configuration-recommended
    
    # If you would like to add tools to your agents, you can learn more about it here:
    # https://docs.crewai.com/concepts/agents#agent-tools
    @agent
    def vision_agent(self) -> Agent:
        return Agent(
            config=self.agents_config['vision_agent'], # type: ignore[index]
            verbose=True,

            llm= llm,
            max_iter=10,
            tools =self.get_mcp_tools("download_studies","m0009_1","dicom_metadata"),
            a2a=a2a_config("VISION_A2A_PORT"),
            #tools =[DicomMetadataTool, HeadCTVisionTool],
            #reasoning=True,  #chama LLM para ajudar a planear, ver com o costumizing prompts
            #max_reasoning_attempts=3

        )



    @task
    def vision_task(self) -> Task:
        return Task(
            config=self.tasks_config['vision_task'],  # type: ignore[index]
            agent=self.vision_agent(),
            output_pydantic=Diagnosis,
            #tools =[DicomMetadataTool, HeadCTTriageTool],
            #guardrail=review_guardrail,
            #guardrail_max_retries=5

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
