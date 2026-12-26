"""Phase D: the website in a real browser. Register, sign out, sign in, scan an image."""

import asyncio
import os
import uuid

from common import PASSWORD, sample_png
from playwright.async_api import async_playwright, expect

FRONTEND_URL = os.getenv("E2E_FRONTEND_URL", "http://localhost:3000")


async def main() -> None:
    email = f"phased_{uuid.uuid4().hex[:8]}@test.com"
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page()
        heading = page.get_by_role("heading", name="Dashboard: Phase D User")

        await page.goto(f"{FRONTEND_URL}/register")
        await page.fill("#register-name", "Phase D User")
        await page.fill("#register-email", email)
        await page.fill("#register-password", PASSWORD)
        await page.fill("#register-confirm", PASSWORD)
        await page.check("input[type='checkbox']")
        await page.click("button[type='submit']")
        await expect(heading).to_be_visible(timeout=15000)
        print("Registered and signed in")

        await page.reload()
        await expect(heading).to_be_visible(timeout=15000)
        print("Still signed in after reloading the page")

        await page.get_by_role("button", name="Sign out").click()
        await expect(heading).to_be_hidden()
        await page.reload()
        await expect(page.get_by_role("heading", name="Dashboard")).to_be_visible()
        await expect(heading).to_be_hidden()
        print("Signed out")

        await page.goto(f"{FRONTEND_URL}/login")
        await page.fill("#login-email", email)
        await page.fill("#login-password", "Wrong" + PASSWORD)
        await page.click("button[type='submit']")
        await expect(page.get_by_text("Incorrect email or password")).to_be_visible()
        print("Wrong password refused")

        await page.fill("#login-password", PASSWORD)
        await page.click("button[type='submit']")
        await expect(heading).to_be_visible(timeout=15000)
        print("Signed in again")

        await page.set_input_files(
            "input[type='file']",
            {"name": "d.png", "mimeType": "image/png", "buffer": sample_png()},
        )
        await page.get_by_role("button", name="Analyse image").click()
        await expect(page.get_by_role("cell", name="d.png")).to_be_visible(
            timeout=30000
        )
        print("Image scanned and listed")
        await browser.close()
    print("ALL PHASE D RUNTIME VERIFICATIONS PASSED!")


if __name__ == "__main__":
    asyncio.run(main())
