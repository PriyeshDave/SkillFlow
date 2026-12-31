"""
Publishes a Markdown lesson to dev.to via its public API.

Uses dev.to's native "series" field, which groups posts together and gives
readers automatic "Part X" navigation on the platform itself -- a good
complement to the recap/preview text baked into each post by the pipeline.
"""
from __future__ import annotations

import os

import frontmatter
import requests

from src.utils.settings import get_settings

DEVTO_API = "https://dev.to/api/articles"
PAGE_SIZE = 100


def find_existing_article(title: str, api_key: str, published: bool) -> dict | None:
    """
    Returns your existing dev.to article with this exact title, or None.
    When publishing publicly, only live articles count, so an unpublished
    dev.to draft with the same title doesn't block the real post.
    """
    endpoint = f"{DEVTO_API}/me/{'published' if published else 'all'}"
    page = 1
    while True:
        resp = requests.get(
            endpoint,
            headers={"api-key": api_key},
            params={"page": page, "per_page": PAGE_SIZE},
            timeout=30,
        )
        if not resp.ok:
            print(f"[devto] Could not list articles ({resp.status_code}): {resp.text}")
        resp.raise_for_status()

        articles = resp.json()
        for article in articles:
            if article["title"].strip() == title.strip():
                return article
        if len(articles) < PAGE_SIZE:
            return None
        page += 1


def publish_to_devto(markdown_path: str) -> dict:
    api_key = os.environ.get("DEVTO_API_KEY")
    if not api_key:
        raise RuntimeError("DEVTO_API_KEY is not set.")

    with open(markdown_path) as f:
        post = frontmatter.load(f)

    settings = get_settings()["publishing"]["devto"]

    title = post["title"]
    published = settings["publish_status"] == "public"

    existing = find_existing_article(title, api_key, published)
    if existing:
        print(f"[devto] Already on dev.to, not posting again: {existing.get('url')}")
        return existing

    payload = {
        "article": {
            "title": title,
            "published": published,
            "body_markdown": post.content,
            "tags": settings["tags"],
            "series": settings["series_name"],
        }
    }

    resp = requests.post(
        DEVTO_API,
        headers={
            "api-key": api_key,
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=30,
    )

    if not resp.ok:
        print(f"[devto] Request failed ({resp.status_code}): {resp.text}")
    resp.raise_for_status()

    data = resp.json()
    print(f"[devto] Published: {data.get('url')}")
    return data


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python -m src.publishing.devto_publish <markdown_path>")
        sys.exit(1)
    publish_to_devto(sys.argv[1])
