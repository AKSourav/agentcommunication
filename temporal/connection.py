import os
from pathlib import Path

from temporalio.client import Client
from temporalio.service import TLSConfig


async def connect() -> Client:
    address = os.getenv("TEMPORAL_ADDRESS", "localhost:7233")
    namespace = os.getenv("TEMPORAL_NAMESPACE", "default")

    # Option 1: API key (Temporal Cloud)
    if api_key := os.getenv("TEMPORAL_API_KEY"):
        return await Client.connect(
            address, namespace=namespace, api_key=api_key, tls=True
        )

    # Option 2: mutual TLS (self-hosted or Temporal Cloud)
    if cert := os.getenv("TEMPORAL_TLS_CERT"):
        ca = os.getenv("TEMPORAL_TLS_CA")  # only for a private CA
        tls = TLSConfig(
            client_cert=Path(cert).read_bytes(),
            client_private_key=Path(os.environ["TEMPORAL_TLS_KEY"]).read_bytes(),
            server_root_ca_cert=Path(ca).read_bytes() if ca else None,
        )
        return await Client.connect(address, namespace=namespace, tls=tls)

    # Option 3: no auth, for the local dev server only
    return await Client.connect(address, namespace=namespace)
