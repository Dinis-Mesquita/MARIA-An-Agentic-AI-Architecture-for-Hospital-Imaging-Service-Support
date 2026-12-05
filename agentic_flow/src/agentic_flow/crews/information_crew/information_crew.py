from crewai import Agent, Crew, Process, Task
from llm_config import make_llm
from pydantic import BaseModel, Field
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent
from typing import List, Literal, Optional
#from crewai_tools import FileReadTool
#from tools.textreader import textreader
#from tools.rag_ich_assistant.rag_ich_tool import ICHRagTool
#file_tool = FileReadTool()
from crewai_tools import MCPServerAdapter
from a2a_config import a2a_config
from mcp_client import mcp_server


llm = make_llm()


class ArticleSource(BaseModel):
    """Citation copied from one ich_rag_retrieval article."""

    title: str = Field(description="Article title copied from ich_rag_retrieval. Not an empty string.")
    authors: List[str] = Field(description="Author names copied in the tool's order. Not an empty list when the tool listed authors.")
    journal: str = Field(description="Journal name copied from the tool. Empty string only when the tool left it blank.")
    year: str = Field(description="Publication year copied from the tool.")
    doi: str = Field(description="DOI copied from the tool. Empty string only when the tool did not return one.")
    pmid: str = Field(description="PMID copied from the tool. Empty string only when the tool did not return one.")
    url: str = Field(description="article_url from the tool, or link when article_url is empty.")
    database: str = Field(description="The article's source value from the tool, such as pubmed or europepmc.")


class KnowledgeSource(BaseModel):
    """Citation copied from one search_clinical_knowledge passage."""

    source: str = Field(description="Source name copied from the passage. Not an empty string.")
    score: float = Field(description="Similarity score copied from the passage. Not 0 unless the tool returned 0.")


class DocumentSource(BaseModel):
    """Citation copied from one txt_or_pdf_read file."""

    file: str = Field(description="File name copied from txt_or_pdf_read. Not an empty string.")


class InformationItem(BaseModel):
    tool_name: Literal["ich_rag_retrieval", "search_clinical_knowledge", "txt_or_pdf_read"] = Field(
        description=(
            "The tool that returned this item. Only ich_rag_retrieval, "
            "search_clinical_knowledge, or txt_or_pdf_read. Not a diagnosis "
            "step, and not download_studies, dicom_metadata, or m0009_1."
        )
    )
    reference_number: int = Field(
        description="Sequential reference number assigned to this item, starting at 1."
    )
    evidence: str = Field(
        description=(
            "Verbatim text copied from the tool named in tool_name. Not the "
            "diagnosis, not a probability, not a GradCAM note, and not the "
            "draft report. Do not infer. Do not put citation fields in this text."
        )
    )
    article_source: Optional[ArticleSource] = Field(
        default=None,
        description=(
            "Null, unless tool_name is ich_rag_retrieval. Then one object "
            "copied from that article. Never an empty object, never empty "
            "strings standing in for a missing article, and never a string."
        ),
    )
    knowledge_source: Optional[KnowledgeSource] = Field(
        default=None,
        description=(
            "Null, unless tool_name is search_clinical_knowledge. Then one "
            "object with that passage's source and score. Never an empty "
            "object, never a score of 0 in place of a missing passage, and "
            "never a string."
        ),
    )
    document_source: Optional[DocumentSource] = Field(
        default=None,
        description=(
            "Null, unless tool_name is txt_or_pdf_read. Then one object with "
            "that file name. Never an empty object, never an empty file name, "
            "and never a string."
        ),
    )


class InformationContext(BaseModel):
    items: List[InformationItem] = Field(
        description=(
            "One entry per article or passage returned by ich_rag_retrieval, "
            "search_clinical_knowledge, or txt_or_pdf_read. Empty when those "
            "tools returned nothing you can quote. Not a restatement of the "
            "diagnosis."
        )
    )



        
@CrewBase
class InformationCrew():

    mcp_server_params = [mcp_server("INFORMATION_MCP")]
    

    agents: List[BaseAgent]
    tasks: List[Task]

    # Learn more about YAML configuration files here:
    # Agents: https://docs.crewai.com/concepts/agents#yaml-configuration-recommended
    # Tasks: https://docs.crewai.com/concepts/tasks#yaml-configuration-recommended
    
    # If you would like to add tools to your agents, you can learn more about it here:
    # https://docs.crewai.com/concepts/agents#agent-tools
    @agent
    def information_agent(self) -> Agent:
        return Agent(
            config=self.agents_config['information_agent'], # type: ignore[index]
            verbose=True,

            llm= llm,
            # Four turns: the tools the job needs, then one rejected repeat.
            # The next turn is forced to answer instead of calling them again.
            max_iter=4,
            tools =self.get_mcp_tools( "search_clinical_knowledge","ich_rag_retrieval","txt_or_pdf_read"),
            a2a=a2a_config("INFORMATION_A2A_PORT"),
            #tools=[ ICHRagTool()],#textreader(),
            #output_pydantic=InformationContext
            #reasoning=True,  #chama LLM para ajudar a planear, ver com o costumizing prompts
            #max_reasoning_attempts=3"ich_rag_retrieval",

        )



    @task
    def information_task(self) -> Task:
        return Task(
            config=self.tasks_config['information_task'],  # type: ignore[index]
            agent=self.information_agent(),
            output_pydantic=InformationContext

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
            #stream= True,
            
        )
