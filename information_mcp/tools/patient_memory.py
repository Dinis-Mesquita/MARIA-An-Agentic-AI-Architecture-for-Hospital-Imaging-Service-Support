"""
MCP tools: record_finding, get_patient_history

Longitudinal patient memory stored as a graph in Neo4j:

    (:Patient {id})-[:HAS_STUDY]->(:Study {id})-[:HAS_FINDING]->(:Finding)
    (:Finding)-[:FOLLOWED_BY]->(:Finding)      chronological chain per patient

record_finding appends one Finding and chains it to the patient's
previous Finding; get_patient_history reads that timeline back in
recorded order. Agents call these MCP tools directly. fetch_history()
and save_finding() below are the implementations those tools use.

Identifiers are stored exactly as given and matched exactly, so a
reformatted or invented patient_id/study_id silently creates a separate
patient/study instead of extending the right history.

Runs inside the "information-mcp" container and reaches Neo4j through
GRAPH_DB_URI (compose service name, e.g. bolt://neo4j:7687), never by
localhost — the 127.0.0.1:7474/7687 mappings in docker-compose.yml are
only for inspecting the graph from the host.
"""

import os
from audit_logger import log_event, require_caller
from neo4j import GraphDatabase

_driver = GraphDatabase.driver(
    os.environ["GRAPH_DB_URI"],
    auth=(
        os.environ["GRAPH_DB_USER"],
        os.environ["GRAPH_DB_PASSWORD"],
    ),
)


def fetch_history(patient_id: str) -> list[dict]:
    """Findings for this patient, oldest first. Empty when none are recorded."""
    with _driver.session() as session:
        result = session.run(
            """
            MATCH (p:Patient {id: $patient_id})-[:HAS_STUDY]->(s:Study)-[:HAS_FINDING]->(f:Finding)
            RETURN s.id AS study_id, properties(f) AS props
            ORDER BY f.recorded_at
            """,
            patient_id=patient_id,
        )
        rows = []
        for r in result:
            row = dict(r["props"])
            row["study_id"] = r["study_id"]
            row["recorded_at"] = str(row.get("recorded_at", ""))
            rows.append(row)
        return rows


def save_finding(patient_id: str, study_id: str, text: str, run_id: str) -> dict:
    """Appends one Finding for this study and links it after the patient's previous one."""
    with _driver.session() as session:
        session.run(
            """
            MERGE (p:Patient {id: $patient_id})
            MERGE (s:Study {id: $study_id})
            MERGE (p)-[:HAS_STUDY]->(s)
            CREATE (f:Finding)
            SET f.text = $text, f.run_id = $run_id, f.recorded_at = datetime()
            MERGE (s)-[:HAS_FINDING]->(f)
            WITH p, f
            OPTIONAL MATCH (p)-[:HAS_STUDY]->(:Study)-[:HAS_FINDING]->(prev:Finding)
            WHERE prev.recorded_at < f.recorded_at
            WITH f, prev ORDER BY prev.recorded_at DESC LIMIT 1
            FOREACH (_ IN CASE WHEN prev IS NOT NULL THEN [1] ELSE [] END |
                CREATE (prev)-[:FOLLOWED_BY]->(f)
            )
            """,
            patient_id=patient_id, study_id=study_id,
            text=text, run_id=run_id,
        )
    return {"status": "ok"}


def register(mcp):

    @mcp.tool()
    def record_finding(
        patient_id: str,
        study_id: str,
        text: str,
        run_id: str = "",
        user_id: str = "",
        agent_id: str = "",
        system_id: str = "",
    ) -> dict:
        """
        Saves the diagnostic finding of the current encounter into the
        patient's history graph, linked to the study it came from and
        chained after the patient's previous finding. Call it once per
        study, only after the diagnosis is final. Returns {"status": "ok"}. 

        Args:
            patient_id: The patient's ID (DICOM PatientID) exactly as given in
                your inputs. Never invent, guess, shorten, or reformat it.
            study_id: The DICOM StudyInstanceUID of the study this finding
                belongs to, exactly as given in your inputs. Never use a
                patient ID or a series UID here.
            text: The full diagnostic content for this encounter (diagnosis +
                justification + draft report, combined), not a shortened summary.
                Only content produced in this run; never invent findings.
            run_id: Filled automatically. Do not pass this. Never generate one.
            user_id: Filled automatically. Do not pass this. Never generate one.
            agent_id: Filled automatically. Do not pass this. Never generate one.
            system_id: Filled automatically. Do not pass this. Never generate one.
                The call is refused when user_id, run_id, agent_id, or system_id is missing.
        """
        require_caller(
            "finding_recorded",
            study_id or "-",
            user_id=user_id,
            run_id=run_id,
            agent_id=agent_id,
            system_id=system_id,
        )
        saved = save_finding(patient_id, study_id, text, run_id)
        log_event(
            "finding_recorded",
            study_id,
            user_id=user_id,
            run_id=run_id,
            agent_id=agent_id,
            system_id=system_id,
            patient_id=patient_id,
        )
        return saved

    @mcp.tool()
    def get_patient_history(patient_id: str, user_id: str = "", run_id: str = "", agent_id: str = "", system_id: str = "") -> list[dict]:
        """
        Returns the patient's previously recorded findings, oldest first, so
        the current study can be compared with prior ones (e.g. hematoma
        growth, new lesions). Each entry has study_id, run_id, recorded_at
        and text. An empty list means no prior findings are recorded for this
        patient — say so, never assume or invent a history. Call this tool only once per patient.

        Args:
            patient_id: The patient's ID (DICOM PatientID) exactly as given in
                your inputs. Never invent, guess, shorten, or reformat it.
            user_id: Filled automatically. Do not pass this. Never generate one.
            run_id: Filled automatically. Do not pass this. Never generate one.
            agent_id: Filled automatically. Do not pass this. Never generate one.
            system_id: Filled automatically. Do not pass this. Never generate one.
                The call is refused when user_id, run_id, agent_id, or system_id is missing.
        """
        require_caller(
            "patient_history_read",
            "-",
            user_id=user_id,
            run_id=run_id,
            agent_id=agent_id,
            system_id=system_id,
        )
        history = fetch_history(patient_id)
        log_event(
            "patient_history_read",
            "-",
            user_id=user_id,
            run_id=run_id,
            agent_id=agent_id,
            system_id=system_id,
            patient_id=patient_id,
            count=len(history),
        )
        return history