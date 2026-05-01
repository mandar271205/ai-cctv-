try:
    from modules.blockchain_system import identity_chain
except Exception:
    identity_chain = None


def verify_access(person_id, zone):
    if identity_chain is None:
        return {"authorized": False, "reason": "identity registry unavailable"}
    return identity_chain.verify_access(person_id, zone)
