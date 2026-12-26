"""Phase C: a queued image job runs to completion and returns the detector's result."""

import asyncio

from common import API_URL, sample_png, sign_in, wait_for_job
import httpx


async def main() -> None:
    async with httpx.AsyncClient(timeout=30.0) as client:
        await sign_in(client, "Phase C User", "phasec_user@test.com")
        upload = await client.post(
            f"{API_URL}/detect/image",
            files={"file": ("c.png", sample_png(), "image/png")},
        )
        assert upload.status_code == 202, upload.text
        job = await wait_for_job(client, upload.json()["job_id"])
    assert job["status"] == "completed", job
    assert job["result"], "A completed job must carry its result"
    print("Result:", job["result"])
    print("ALL PHASE C RUNTIME VERIFICATIONS PASSED!")


if __name__ == "__main__":
    asyncio.run(main())
