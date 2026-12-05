import requests
from audit_logger import log_event
from mcp.server.fastmcp import FastMCP
from typing import Any, Dict, List, Optional, Literal
BodyPart = Literal[
    "Head",
    "Neck",
    "Chest",
    "Breast",
    "Abdomen",
    "Pelvis",
    "Extremity",
    "Upper extremity",
    "Lower extremity",
    "Whole body"
]

Modality = Literal[
    "AB", "BR", "CA", "CH", "CT", "ER", "FL", "GI", "GU",
    "HN", "IR", "MI", "MK", "MR", "NM", "NR", "OB", "OI",
    "OT", "PD", "PET", "QI", "RS", "US", "VI", "XR"
]

def register(mcp: FastMCP) -> None:

    @mcp.tool()
    def list_templates(modality: Optional[Modality]= None, body_part: Optional[str] = None, user_id: str = "", run_id: str = "", agent_id: str = "", system_id: str = ""):
        """
        Lists all available templates for producing a draft report. Try to be specific
       
        Can filter by modality and/or body part. 

        Args:
            body_part: Optional body part to filter by. Try to be specific, for example: "brain".
            modality: Optional modality to filter by.
                    List of all available modalities:
                        "AB": "Abdominal Radiology",
                        "BR": "Breast Imaging",
                        "CA": "Cardiac Radiology",
                        "CH": "Chest Radiology",
                        "CT": "Computed Tomography",
                        "ER": "Emergency Radiology",
                        "FL": "Fluoroscopy",
                        "GI": "Gastrointestinal Radiology",
                        "GU": "Genitourinary Radiology",
                        "HN": "Head and Neck",
                        "IR": "Interventional Radiology",
                        "MI": "Molecular Imaging",
                        "MK": "Musculoskeletal Radiology",
                        "MR": "Magnetic Resonance Imaging",
                        "NM": "Nuclear Medicine",
                        "NR": "Neuroradiology",
                        "OB": "OB/GYN Radiology",
                        "OI": "Oncologic Imaging",
                        "OT": "Other",
                        "PD": "Pediatric Radiology",
                        "PET": "Positron Emission Tomography",
                        "QI": "Quality Improvement",
                        "RS": "Research",
                        "US": "Ultrasound",
                        "VI": "Vascular Imaging",
                        "XR": "Projection Radiography",
            user_id: Filled automatically. Do not pass this. Never generate one.
            run_id: Filled automatically. Do not pass this. Never generate one.
            agent_id: Filled automatically. Do not pass this. Never generate one.
            system_id: Filled automatically. Do not pass this. Never generate one.
        """
        log_event(
            "templates_listed",
            "-",
            user_id=user_id,
            run_id=run_id,
            agent_id=agent_id,
            system_id=system_id,
        )
        if modality is None:
            modality = ""
        if body_part is None:
            body_part = ""
        
        BASE_URL = f"https://api3.rsna.org/radreport/v1/templates?search={body_part}&specialty={modality}"
        response = requests.get(BASE_URL, timeout=10)
        response.raise_for_status()
        return response.json()