from app.services.vector_store import GuidelineVectorStore


class RetrieverAgent:
    def __init__(self, vector_store: GuidelineVectorStore | None = None) -> None:
        self.vector_store = vector_store or GuidelineVectorStore()

    def build_query(self, vitals: dict, risk_score: float) -> str:
        map_val = vitals.get("map")
        lactate = vitals.get("lactate")
        rr = vitals.get("rr")
        spo2 = vitals.get("spo2")

        is_hypotensive = map_val is not None and map_val < 65
        high_lactate = lactate is not None and lactate >= 2.0

        # Always anchor on core SSC 2021 early-management bundle
        parts = [
            f"Surviving Sepsis Campaign 2021 screening initial resuscitation "
            f"antimicrobial timing blood cultures (risk {risk_score:.2f})"
        ]

        if is_hypotensive or high_lactate:
            parts.append("septic shock 30 mL/kg crystalloid lactate reassessment")
        else:
            parts.append("possible sepsis without shock 3 hour antimicrobial assessment")

        if is_hypotensive:
            parts.append("hypotension MAP target 65 mm Hg first-line vasopressor norepinephrine")
        if high_lactate:
            parts.append("elevated lactate tissue hypoperfusion capillary refill time")
        # Only pull respiratory/ARDS chunks when oxygenation is actually impaired
        if spo2 is not None and spo2 < 92:
            parts.append("hypoxemia oxygen therapy respiratory failure")
        elif rr is not None and rr >= 28:
            parts.append("severe tachypnea respiratory distress")

        return " ".join(parts)

    def retrieve(self, vitals: dict, risk_score: float, top_k: int = 5) -> tuple[str, list[dict]]:
        query = self.build_query(vitals, risk_score)
        chunks = self.vector_store.search(query=query, top_k=top_k)
        return query, chunks
