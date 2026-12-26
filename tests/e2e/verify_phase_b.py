"""Phase B: sign in, queue an image job and read it back, all through the gateway."""

import asyncio

from common import API_URL, sample_png, sign_in
import httpx


async def main() -> None:
    async with httpx.AsyncClient(timeout=30.0) as client:
        refused = await client.post(
            f"{API_URL}/detect/image",
            files={"file": ("b.png", sample_png(), "image/png")},
        )
        assert refused.status_code == 401, "Upload without signing in must be refused"

        await sign_in(client, "Phase B User", "phaseb_user@test.com")
        upload = await client.post(
            f"{API_URL}/detect/image",
            files={"file": ("b.png", sample_png(), "image/png")},
        )
        assert upload.status_code == 202, upload.text

        job = await client.get(f"{API_URL}/jobs/{upload.json()['job_id']}")
        assert job.status_code == 200, job.text
        assert job.json()["modality"] == "image"
        print(f"Job stored with status {job.json()['status']}")

        await client.post(f"{API_URL}/auth/logout")
        after = await client.get(f"{API_URL}/auth/me")
        assert after.status_code == 401, "Signing out must end the session"
    print("ALL PHASE B RUNTIME VERIFICATIONS PASSED!")


if __name__ == "__main__":
    asyncio.run(main())
