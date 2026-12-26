"""Shared steps of the live checks: sign in through the gateway, wait for a job."""

import asyncio
import os
import struct
from typing import Any
import zlib

import httpx

API_URL = os.getenv("E2E_API_GATEWAY_URL", "http://localhost:8000/api/v1")
PASSWORD = "StrongPassword123!"


async def sign_in(client: httpx.AsyncClient, name: str, email: str) -> None:
    """Register the test user if needed and sign in. The client keeps the cookies."""
    await client.post(
        f"{API_URL}/auth/register",
        json={"name": name, "email": email, "password": PASSWORD},
    )
    response = await client.post(
        f"{API_URL}/auth/login", json={"email": email, "password": PASSWORD}
    )
    response.raise_for_status()


def sample_png(size: int = 64) -> bytes:
    """A valid colour-gradient PNG."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(kind + data)
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    rows = b"".join(
        b"\0" + bytes(v for x in range(size) for v in (4 * x % 256, 4 * y % 256, 90))
        for y in range(size)
    )
    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


async def wait_for_job(client: httpx.AsyncClient, job_id: str) -> dict[str, Any]:
    """Poll the job until it ends, for at most 60 seconds."""
    states: list[str] = []
    for _ in range(240):
        response = await client.get(f"{API_URL}/jobs/{job_id}")
        response.raise_for_status()
        job = response.json()
        if job["status"] not in states:
            states.append(job["status"])
            print(f"   State: {job['status']}")
        if job["status"] in {"completed", "failed"}:
            return job
        await asyncio.sleep(0.25)
    raise SystemExit(f"Job did not finish in 60 seconds (states seen: {states})")
