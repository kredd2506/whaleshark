"""
Extract all documentation URLs from nrp.ai documentation site.
This script crawls the documentation to find all pages and anchor links.
"""
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse, urldefrag
import json
import time

def extract_page_anchors(url):
    """Extract all anchor links (#section) from a single page."""
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'html.parser')

        anchors = set()
        # Find all elements with id attribute (these are potential anchor targets)
        for element in soup.find_all(id=True):
            anchor_id = element.get('id')
            if anchor_id:
                anchors.add(f"{url}#{anchor_id}")

        return sorted(list(anchors))
    except Exception as e:
        print(f"  Error extracting anchors from {url}: {e}")
        return []

def extract_all_doc_urls(base_url="https://nrp.ai/documentation/", max_pages=None):
    """
    Extract all documentation URLs including anchor links.
    Returns a dict with 'pages' (main URLs) and 'all_urls' (pages + anchors).
    """
    visited = set()
    pages = set()
    to_visit = [base_url]

    print(f"Starting crawl from {base_url}")
    print("=" * 80)

    while to_visit:
        url = to_visit.pop(0)

        # Remove any existing anchors from URL
        url, _ = urldefrag(url)

        # Ensure trailing slash for consistency
        if not url.endswith('/'):
            url = url + '/'

        # Skip if already visited
        if url in visited:
            continue

        # Stop if we've reached max pages (for testing)
        if max_pages and len(visited) >= max_pages:
            print(f"\nReached max pages limit ({max_pages})")
            break

        print(f"\n[{len(visited)+1}] Crawling: {url}")
        visited.add(url)

        try:
            response = requests.get(url, timeout=15)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, 'html.parser')

            # Add main page URL
            pages.add(url)
            print(f"  ✓ Page added")

            # Find all links in the navigation sidebar and content
            links_found = 0
            for anchor in soup.find_all('a', href=True):
                href = anchor['href']
                full_url = urljoin(url, href)

                # Remove anchor for page URL
                page_url, _ = urldefrag(full_url)

                # Ensure trailing slash
                if page_url and not page_url.endswith('/'):
                    page_url = page_url + '/'

                # Only include URLs from nrp.ai/documentation/
                if page_url.startswith(base_url):
                    # Add to crawl queue if not visited
                    if page_url not in visited and page_url not in to_visit:
                        to_visit.append(page_url)
                        links_found += 1

            print(f"  ✓ Found {links_found} new pages to crawl")
            print(f"  → Queue: {len(to_visit)} pages remaining")

            # Small delay to be polite to the server
            time.sleep(0.5)

        except Exception as e:
            print(f"  ✗ Error: {e}")

    print("\n" + "=" * 80)
    print(f"Crawling complete! Found {len(pages)} unique pages")
    print("=" * 80)

    # Now extract anchors from all pages
    print(f"\nExtracting anchors from {len(pages)} pages...")
    print("=" * 80)

    all_urls = set(pages)  # Start with all pages

    for i, page_url in enumerate(sorted(pages), 1):
        print(f"\n[{i}/{len(pages)}] Extracting anchors from: {page_url}")
        anchors = extract_page_anchors(page_url)

        if anchors:
            print(f"  ✓ Found {len(anchors)} anchors")
            all_urls.update(anchors)
        else:
            print(f"  → No anchors found")

        time.sleep(0.3)

    print("\n" + "=" * 80)
    print(f"Complete! Total URLs: {len(all_urls)} ({len(pages)} pages + {len(all_urls) - len(pages)} anchors)")
    print("=" * 80)

    return {
        'pages': sorted(list(pages)),
        'all_urls': sorted(list(all_urls))
    }

if __name__ == "__main__":
    print("Extracting all documentation URLs from nrp.ai...")
    print()

    result = extract_all_doc_urls()

    # Save to file
    print("\nSaving results...")
    with open('doc_urls.json', 'w') as f:
        json.dump(result, f, indent=2)

    print(f"\n✓ Results saved to doc_urls.json")
    print(f"  - Pages: {len(result['pages'])}")
    print(f"  - Total URLs (pages + anchors): {len(result['all_urls'])}")
    print(f"  - Anchors: {len(result['all_urls']) - len(result['pages'])}")

    print("\nSample page URLs:")
    for url in result['pages'][:5]:
        print(f"  {url}")

    print("\nSample anchor URLs:")
    anchor_samples = [u for u in result['all_urls'] if '#' in u][:5]
    for url in anchor_samples:
        print(f"  {url}")
