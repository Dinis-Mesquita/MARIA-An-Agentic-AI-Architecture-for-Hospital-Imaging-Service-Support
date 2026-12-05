import re
import requests
from audit_logger import log_event
from mcp.server.fastmcp import FastMCP


def parse_radreport_template(template_html: str) -> str:
    """
    Lightly cleans up a RadReport template for LLM consumption without
    touching its structure. The source HTML (headers, sections, labels,
    inputs with their `value` attributes, textareas, and the embedded
    RadLex/LOINC/SNOMED coding block) is left intact — LLMs read this
    fine natively, and any hand-rolled extraction risks silently dropping
    fields on templates that don't match the assumed shape.

    Only pure boilerplate is removed:
    - the external stylesheet <link>, which is meaningless outside a browser
    - redundant whitespace/blank lines from the source formatting
    """
    html = re.sub(r"<link[^>]*>", "", template_html)
    html = re.sub(r"[ \t]+", " ", html)
    html = re.sub(r"\n\s*\n+", "\n", html)
    return html.strip()


def register(mcp: FastMCP) -> None:

    @mcp.tool()
    def retrieve_template(template_id: str, template_version: str, user_id: str = "", run_id: str = "", agent_id: str = "", system_id: str = ""):
        """
        Retrieves a specific template for producing a draft report,
        lightly cleaned up for LLM consumption.

        Args:
            template_id: The ID of the template to retrieve.
            template_version: The version of the template to retrieve.
            user_id: Filled automatically. Do not pass this. Never generate one.
            run_id: Filled automatically. Do not pass this. Never generate one.
            agent_id: Filled automatically. Do not pass this. Never generate one.
            system_id: Filled automatically. Do not pass this. Never generate one.
        """
        log_event(
            "template_retrieved",
            "-",
            user_id=user_id,
            run_id=run_id,
            agent_id=agent_id,
            system_id=system_id,
            template_id=template_id,
        )
        BASE_URL = f"https://api3.rsna.org/radreport/v1/templates/{template_id}/details?{template_version}"
        response = requests.get(BASE_URL, timeout=10)
        response.raise_for_status()
        response = response.json()

        template_html = response["DATA"]["templateData"]
        return parse_radreport_template(template_html)