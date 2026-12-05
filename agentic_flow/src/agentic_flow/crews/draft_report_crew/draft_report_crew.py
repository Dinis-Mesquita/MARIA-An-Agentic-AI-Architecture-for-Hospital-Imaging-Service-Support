from crewai import Agent, Crew, Process, Task
from crewai.project import before_kickoff
from llm_config import make_llm
from pydantic import BaseModel, Field
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent
from typing import List
# If you want to run a snippet of code before or after the crew starts,
# you can use the @before_kickoff and @after_kickoff decorators
# https://docs.crewai.com/concepts/crews#example-crew-class-with-decorators
from crews.review_crew.review_crew import ReviewCrew, review_guardrail
#from crewai_tools import FileWriterTool, FileReadTool
#from tools.test_tools.mock_tool import MockTool
from crewai_tools import MCPServerAdapter
from a2a_config import a2a_config
from mcp_client import mcp_server
#file_writer_tool = FileWriterTool()
#mock_tool = MockTool()
from crewai.tasks.task_output import TaskOutput

llm = make_llm()

class DraftReport(BaseModel):

    report: str = Field(
        description=(
            "Markdown only, no HTML. Each section is a heading. Each HTML "
            "paragraph is one line: keep the label text, then _____ or the "
            "stated value, then any unit. A template preset the diagnosis "
            "does not confirm is _____ (default: preset). A select is "
            "every option separated by ' / ', with no default mark. "
            "Fill a blank only when the diagnosis or the job description "
            "states it. Never print an input name, and never write a "
            "preset as if it were a finding."
        )
    )




@CrewBase
class DraftReportCrew():
    
    mcp_server_params = [mcp_server("INFORMATION_MCP")]
    agents: List[BaseAgent]
    tasks: List[Task]

    @before_kickoff
    def capture_inputs(self, inputs):
        self._kickoff_inputs = inputs or {}
        #print(f"exemplo_inputs:{inputs}")
        return inputs


    @agent
    def draft_report_agent(self) -> Agent:
        return Agent(
            config=self.agents_config['draft_report_agent'], # type: ignore[index]
            verbose=True,

            llm= llm,
            tools =self.get_mcp_tools("list_templates", "retrieve_template"),
            a2a=a2a_config("DRAFT_REPORT_A2A_PORT"),
            # Two turns: list_templates, then retrieve_template.
            # The next turn is forced to write the report instead of calling a tool.
            max_iter=3,
            #reasoning=True,  #chama LLM para ajudar a planear, ver com o costumizing prompts
            #max_reasoning_attempts=3

        )



    
    @task
    def draft_report_task(self) -> Task:
        def guardrail_with_context(output: TaskOutput):
            return review_guardrail(
                output,
                extra_context=self._kickoff_inputs,
            )

        return Task(
            config=self.tasks_config['draft_report_task'],
            agent=self.draft_report_agent(),
            output_pydantic=DraftReport,
            guardrail=guardrail_with_context,   # was review_guardrail
            guardrail_max_retries=5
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
