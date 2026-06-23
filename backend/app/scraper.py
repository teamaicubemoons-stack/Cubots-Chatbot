import os
import re
import json
import time
import asyncio
import threading
import urllib.parse
from crawlee.crawlers import PlaywrightCrawler
from crawlee.crawlers import PlaywrightCrawlingContext

# Resolve path to website_knowledge.json in backend root directory
BACKEND_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KNOWLEDGE_FILE_PATH = os.path.join(BACKEND_ROOT, "website_knowledge.json")

# Set storage directory for Crawlee to avoid cluttering the workspace root
os.environ['CRAWLEE_STORAGE_DIR'] = os.path.join(BACKEND_ROOT, ".crawlee")

def clean_text(text):
    text = re.sub(r'\n+', '\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    return "\n".join(lines)

def load_knowledge():
    if os.path.exists(KNOWLEDGE_FILE_PATH):
        try:
            with open(KNOWLEDGE_FILE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[Scraper] Error loading knowledge file: {e}")
    return {}

def save_knowledge(data):
    try:
        with open(KNOWLEDGE_FILE_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
        print(f"[Scraper] Successfully updated website knowledge cache at {KNOWLEDGE_FILE_PATH}")
    except Exception as e:
        print(f"[Scraper] Error saving knowledge file: {e}")

async def run_crawlee_scraper():
    print("[Scraper] Running PlaywrightCrawler for Cubemoons and Cubots...")
    
    urls = [
        # Cubots URLs
        "https://cubots.ai/",
        "https://cubots.ai/about",
        "https://cubots.ai/services",
        "https://cubots.ai/why-us",
        "https://cubots.ai/industries",
        "https://cubots.ai/contact",
        "https://cubots.ai/blogs",
        "https://cubots.ai/blogs/predictive-analytics",
        "https://cubots.ai/blogs/ai-automation",
        "https://cubots.ai/blogs/intelligent-automation",
        "https://cubots.ai/blogs/data-intelligence",
        "https://cubots.ai/blogs/ai-agents",
        
        # Cubemoons URLs
        "https://cubemoons.com/",
        "https://cubemoons.com/products/cubical-os",
        "https://cubemoons.com/ai-and-automation",
        "https://cubemoons.com/web-development",
        "https://cubemoons.com/app-development",
        "https://cubemoons.com/ui-ux-design",
        "https://cubemoons.com/cloud-and-devops",
        "https://cubemoons.com/saas-development",
        "https://cubemoons.com/it-consultancy",
        "https://cubemoons.com/digital-marketing",
        "https://cubemoons.com/our-process",
        "https://cubemoons.com/careers",
        "https://cubemoons.com/contact-us",
        "https://cubemoons.com/blogs",
        "https://cubemoons.com/industries/healthcare",
        "https://cubemoons.com/industries/education",
        "https://cubemoons.com/industries/e-commerce",
        "https://cubemoons.com/industries/saas-and-startups",
        "https://cubemoons.com/industries/real-estate"
    ]
    
    # Load current knowledge as base
    knowledge = load_knowledge()
    
    # Initialize PlaywrightCrawler
    crawler = PlaywrightCrawler(
        max_requests_per_crawl=len(urls) + 5,
        headless=True,
    )
    
    @crawler.router.default_handler
    async def request_handler(context: PlaywrightCrawlingContext) -> None:
        url = context.request.url
        page = context.page
        context.log.info(f"Scraping dynamic page: {url}")
        
        # Wait for the network to be idle to ensure dynamic content has finished loading
        try:
            await page.wait_for_load_state("networkidle", timeout=5000)
        except Exception:
            pass
            
        # Wait for the loading animation/loader elements to disappear
        try:
            await page.wait_for_selector('[class*="loader"]', state="hidden", timeout=8000)
            await page.wait_for_selector('[class*="loader"]', state="detached", timeout=2000)
        except Exception:
            pass
            
        # Additional small delay to ensure rendering of dynamic text is complete
        await page.wait_for_timeout(1000)
        
        # Try to expand accordions (e.g. FAQ questions)
        try:
            accordions = await page.locator(
                'button[aria-expanded="false"], '
                '.faq-question, '
                '[class*="accordion"] button, '
                '[class*="faq"] button, '
                '[class*="accordion"] .accordion-header, '
                '[class*="faq"] .accordion-header'
            ).all()
            for accordion in accordions:
                try:
                    if await accordion.is_visible():
                        await accordion.click(timeout=1500)
                        await page.wait_for_timeout(150)
                except Exception:
                    pass
        except Exception:
            pass
            
        # Extract page text content excluding navigation, script, style, header, footer
        text_content = await page.evaluate("""() => {
            const clone = document.body.cloneNode(true);
            const ignoreTags = ['script', 'style', 'noscript', 'nav', 'footer', 'header'];
            ignoreTags.forEach(tag => {
                const elements = clone.querySelectorAll(tag);
                elements.forEach(el => el.remove());
            });
            const ignoreSelectors = ['.navbar', '.nav', '.footer', '.header', '#header', '#footer'];
            ignoreSelectors.forEach(selector => {
                const elements = clone.querySelectorAll(selector);
                elements.forEach(el => el.remove());
            });
            return clone.innerText || '';
        }""")
        
        cleaned = clean_text(text_content)
        
        if cleaned:
            parsed_url = urllib.parse.urlparse(url)
            domain = "cubots" if "cubots.ai" in parsed_url.netloc else "cubemoons"
            path = parsed_url.path.strip("/").replace("/", "_") or "homepage"
            name = f"{domain}_{path}"
            
            knowledge[name] = {
                "url": url,
                "content": cleaned
            }

    # Run the crawler
    await crawler.run(urls)
    
    # Save the knowledge base
    save_knowledge(knowledge)
    print("[Scraper] Crawlee background crawl completed.")

def crawl_website_task():
    print("[Scraper] Starting background website crawl for Cubemoons and Cubots...")
    try:
        # Playwright relies on async event loops. Run it in a new event loop in this daemon thread
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(run_crawlee_scraper())
        loop.close()
    except Exception as e:
        print(f"[Scraper] Event loop exception in background crawl: {e}")

def run_bg_scraper():
    # Only run scraper if the file doesn't exist, or if it was modified more than 24 hours ago
    file_exists = os.path.exists(KNOWLEDGE_FILE_PATH)
    should_scrape = False
    
    if not file_exists:
        print("[Scraper] website_knowledge.json not found. Triggering initial scrape...")
        should_scrape = True
    else:
        # Get last modification time of the file
        mtime = os.path.getmtime(KNOWLEDGE_FILE_PATH)
        elapsed = time.time() - mtime
        hours_elapsed = elapsed / 3600
        print(f"[Scraper] website_knowledge.json was last updated {hours_elapsed:.2f} hours ago.")
        
        # 24 hours = 86400 seconds
        if elapsed >= 86400:
            print("[Scraper] website_knowledge.json is older than 24 hours. Triggering daily scrape...")
            should_scrape = True
        else:
            print("[Scraper] Skipping background crawl (already updated within the last 24 hours).")
            
    if should_scrape:
        t = threading.Thread(target=crawl_website_task, daemon=True)
        t.start()

def split_into_chunks(content: str) -> list:
    # Split by punctuation followed by space, or punctuation followed by capital letter, or by newlines
    raw_chunks = re.split(r'(?<=[.!?])\s+|(?<=[.!?])(?=[A-Z])|\n+', content)
    chunks = []
    for chunk in raw_chunks:
        chunk_strip = chunk.strip()
        if not chunk_strip:
            continue
        # If chunk is too long, subdivide it by words
        if len(chunk_strip) <= 250:
            chunks.append(chunk_strip)
        else:
            words = chunk_strip.split(" ")
            curr = []
            curr_len = 0
            for word in words:
                curr.append(word)
                curr_len += len(word) + 1
                if curr_len >= 180:
                    chunks.append(" ".join(curr))
                    curr = []
                    curr_len = 0
            if curr:
                chunks.append(" ".join(curr))
    return chunks

def get_website_context(query: str) -> str:
    knowledge = load_knowledge() or {}
        
    query_clean = query.lower()
    # Find all words in the query that are at least 3 characters long
    words = [w for w in re.findall(r'\w+', query_clean) if len(w) >= 3]
    
    # If no search terms are present (e.g. generic greetings like "hi", "hello"),
    # we return empty context to avoid loading unnecessary context tokens.
    if not words:
        return ""
        
    sentence_scores = []
    
    # Load cleaned text data from cubots_data_cleaned.txt if available
    cleaned_txt_path = os.path.join(BACKEND_ROOT, "cubots_data_cleaned.txt")
    if os.path.exists(cleaned_txt_path):
        try:
            with open(cleaned_txt_path, "r", encoding="utf-8") as f:
                txt_content = f.read()
            if txt_content:
                txt_chunks = split_into_chunks(txt_content)
                for idx, chunk in enumerate(txt_chunks):
                    chunk_strip = chunk.strip()
                    # Ignore separator lines and section headers
                    if len(chunk_strip) < 15 or "===" in chunk_strip or "PAGE:" in chunk_strip:
                        continue
                        
                    score = 0
                    chunk_lower = chunk_strip.lower()
                    
                    for word in words:
                        if word in chunk_lower:
                            # Give high weight to exact word matches in the sentence
                            score += chunk_lower.count(word) * 10
                            
                    # Boost score if query words match the file name key
                    for word in words:
                        if word in "cubots_data_cleaned_txt":
                            score += 2
                            
                    if score > 0:
                        sentence_scores.append({
                            "score": score,
                            "key": "cubots_data_cleaned_txt",
                            "url": "cubots_data_cleaned.txt",
                            "sentence": chunk_strip,
                            "index": idx + 10000  # Offset index to distinguish from JSON entries
                        })
        except Exception as e:
            print(f"[Scraper] Error reading cleaned text file: {e}")

    # Load from crawled JSON knowledge
    for key, data in knowledge.items():
        url = data.get("url", "")
        content = data.get("content", "")
        if not content:
            continue
            
        # Split content into logical sentences or paragraphs
        raw_sentences = split_into_chunks(content)
        
        for idx, sentence in enumerate(raw_sentences):
            sentence_strip = sentence.strip()
            if len(sentence_strip) < 15:
                continue
                
            score = 0
            sentence_lower = sentence_strip.lower()
            
            for word in words:
                if word in sentence_lower:
                    # Give high weight to exact word matches in the sentence
                    score += sentence_lower.count(word) * 10
                    
            # Boost score if query words are in the page key/slug to prioritize context from that specific page
            for word in words:
                if word in key.lower():
                    score += 5
                    
            if score > 0:
                sentence_scores.append({
                    "score": score,
                    "key": key,
                    "url": url,
                    "sentence": sentence_strip,
                    "index": idx
                })
                
    if not sentence_scores:
        return "LOW_CONFIDENCE"
        
    # Check confidence threshold (must have at least one exact keyword match in some sentence)
    max_score = max(x["score"] for x in sentence_scores)
    if max_score < 10:
        return "LOW_CONFIDENCE"
        
    # Sort all matched sentences globally by score descending, then by original index to keep relative order
    sentence_scores.sort(key=lambda x: (x["score"], -x["index"]), reverse=True)
    
    # Take the top 5 most relevant sentences to keep context extremely compact
    top_sentences = sentence_scores[:5]
    
    # Group sentences by page key so they are presented contextually
    grouped_pages = {}
    for item in top_sentences:
        page_key = item["key"]
        if page_key not in grouped_pages:
            grouped_pages[page_key] = {
                "url": item["url"],
                "sentences": []
            }
        grouped_pages[page_key]["sentences"].append((item["index"], item["sentence"]))
        
    context_blocks = []
    for page_key, page_data in grouped_pages.items():
        title = page_key.replace("_", " ").replace("-", " ").title()
        # Sort sentences from the same page chronologically by their original text sequence index
        sorted_sentences = sorted(page_data["sentences"], key=lambda x: x[0])
        combined_text = " ".join([sent for _, sent in sorted_sentences])
        context_blocks.append(f"Page Name: {title}\nURL: {page_data['url']}\nContent:\n{combined_text}\n")
        
    return "\n---\n".join(context_blocks)
