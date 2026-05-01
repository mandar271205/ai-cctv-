try:
    from modules.blockchain_system import evidence_chain
except Exception:
    evidence_chain = None


def add_local_evidence(event_data):
    if evidence_chain is None:
        return None
    return evidence_chain.add_block(event_data)
