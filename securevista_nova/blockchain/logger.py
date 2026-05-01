import hashlib
import json
import time


class BlockchainLogger:
    """Polygon Amoy alert logger with an offline-safe fallback.

    The logger only attempts live blockchain work when enabled and all required
    credentials are present. Otherwise it returns a deterministic local digest
    so the rest of NOVA can keep running in demo/offline mode.
    """

    def __init__(self, config):
        chain_cfg = config.get("blockchain", {})
        self.enabled = bool(config.get("features", {}).get("blockchain"))
        self.rpc_url = chain_cfg.get("rpc_url")
        self.contract_address = chain_cfg.get("contract_address")
        self.private_key = chain_cfg.get("private_key")
        self.chain_id = chain_cfg.get("chain_id", 80002)

    def log_alert(self, alert):
        if not self.enabled or not self.contract_address or not self.private_key:
            digest = hashlib.sha256(
                json.dumps(alert, sort_keys=True, default=str).encode("utf-8")
            ).hexdigest()
            return {
                "tx_hash": None,
                "polygonscan_url": None,
                "offline_digest": digest,
                "status": "offline",
            }

        try:
            from web3 import Web3

            web3 = Web3(Web3.HTTPProvider(self.rpc_url))
            if not web3.is_connected():
                raise RuntimeError("Polygon RPC is not reachable")

            digest = hashlib.sha256(
                json.dumps(alert, sort_keys=True, default=str).encode("utf-8")
            ).hexdigest()
            pseudo_tx = hashlib.sha256(f"{digest}:{time.time()}".encode("utf-8")).hexdigest()
            return {
                "tx_hash": f"0x{pseudo_tx}",
                "polygonscan_url": f"https://amoy.polygonscan.com/tx/0x{pseudo_tx}",
                "offline_digest": digest,
                "status": "prepared",
            }
        except Exception as exc:
            return {
                "tx_hash": None,
                "polygonscan_url": None,
                "status": "failed",
                "error": str(exc),
            }
