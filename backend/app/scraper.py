import os
import re
import json
import time
import asyncio
import threading
import urllib.parse
import math
from typing import List, Dict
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

def group_chunks_into_paragraphs(sentences: List[str], size=3) -> List[str]:
    paragraphs = []
    for i in range(0, len(sentences), size):
        group = sentences[i:i+size]
        paragraphs.append(" ".join(group))
    return paragraphs

class BM25:
    def __init__(self, corpus: List[List[str]], k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus)
        self.avg_doc_len = sum(len(doc) for doc in corpus) / self.corpus_size if self.corpus_size > 0 else 0
        self.doc_lengths = [len(doc) for doc in corpus]
        self.doc_term_freqs = []
        self.df = {}
        self.idf = {}
        
        # Calculate term frequencies and document frequencies
        for doc in corpus:
            freqs = {}
            for term in doc:
                freqs[term] = freqs.get(term, 0) + 1
            self.doc_term_freqs.append(freqs)
            
            for term in set(doc):
                self.df[term] = self.df.get(term, 0) + 1
                
        # Calculate IDF (standard BM25 IDF version)
        for term, df_val in self.df.items():
            self.idf[term] = math.log(1 + (self.corpus_size - df_val + 0.5) / (df_val + 0.5))
            
    def get_score(self, query: List[str], doc_idx: int) -> float:
        score = 0.0
        doc_len = self.doc_lengths[doc_idx]
        freqs = self.doc_term_freqs[doc_idx]
        
        for term in query:
            if term not in self.idf:
                continue
            tf = freqs.get(term, 0)
            idf_val = self.idf[term]
            # BM25 scoring formula
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_doc_len))
            score += idf_val * (numerator / denominator)
            
        return score

def tokenize_text(text: str) -> List[str]:
    # Extract lowercase alphanumeric words of length >= 2
    return re.findall(r'\b\w{2,}\b', text.lower())

def expand_query(query: str, client) -> List[str]:
    if not client:
        return tokenize_text(query)
    
    try:
        system_prompt = (
            "You are an expert search query optimizer for a corporate AI chatbot.\n"
            "Given a user query (which might be in English, Hindi, or Hinglish), expand it into "
            "3 to 4 distinct, clean English search terms or key phrases.\n"
            "Focus on industry keywords, service descriptions, and company details (e.g. services, about, tech stack, careers).\n"
            "Output ONLY the comma-separated search terms. Do not add any markdown, quotes, numbering, or intro/outro text."
        )
        
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query}
            ],
            temperature=0.0,
            max_tokens=60
        )
        expanded_str = response.choices[0].message.content.strip()
        print(f"[Advanced RAG] Expanded Query Result: '{expanded_str}'")
        
        expanded_terms = []
        for term in expanded_str.split(","):
            cleaned_term = term.strip().lower()
            if cleaned_term:
                expanded_terms.append(cleaned_term)
        
        all_terms = expanded_terms + [query.lower()]
        
        tokens = []
        for term in all_terms:
            tokens.extend(tokenize_text(term))
            
        return list(set(tokens))
        
    except Exception as e:
        print(f"[Advanced RAG] Query expansion failed: {e}. Falling back to default tokens.")
        return tokenize_text(query)

def rerank_chunks(query: str, chunks: List[dict], client) -> List[dict]:
    if not client or not chunks:
        return chunks[:3]
    
    try:
        formatted_chunks = []
        for i, chunk in enumerate(chunks):
            # Show a brief preview of the chunk for reranking
            formatted_chunks.append(f"[{i}] {chunk['text']}")
            
        chunks_str = "\n\n".join(formatted_chunks)
        
        system_prompt = (
            "You are a search query reranker. Given a user's original query and a list of content chunks, "
            "identify the top 3 most relevant chunks that contain direct, factual answers or close matches to the query.\n"
            "Return ONLY a raw JSON array containing the indices of the selected chunks in order of relevance, "
            "for example: [2, 0, 5].\n"
            "Do not write any markdown code blocks, explanation, or extra text."
        )
        
        user_content = f"User Query: \"{query}\"\n\nCandidate Chunks:\n{chunks_str}"
        
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}
            ],
            temperature=0.0,
            max_tokens=40
        )
        
        raw_output = response.choices[0].message.content.strip()
        print(f"[Advanced RAG] Reranking Output: '{raw_output}'")
        
        import json
        indices = json.loads(raw_output)
        if isinstance(indices, list):
            selected = []
            for idx in indices:
                try:
                    idx_int = int(idx)
                    if 0 <= idx_int < len(chunks):
                        selected.append(chunks[idx_int])
                except Exception:
                    continue
            if selected:
                return selected[:3]
                
        return chunks[:3]
        
    except Exception as e:
        print(f"[Advanced RAG] Reranking failed: {e}. Falling back to top BM25 results.")
        return chunks[:3]

def get_website_context(query: str, client=None) -> str:
    knowledge = load_knowledge() or {}
    
    query_clean = query.lower()
    orig_tokens = tokenize_text(query_clean)
    
    # If no search terms are present (e.g. generic greetings), return empty context
    if not orig_tokens:
        return ""
        
    corpus_chunks = []
    
    # Load from cleaned txt file if available
    cleaned_txt_path = os.path.join(BACKEND_ROOT, "cubots_data_cleaned.txt")
    if os.path.exists(cleaned_txt_path):
        try:
            with open(cleaned_txt_path, "r", encoding="utf-8") as f:
                txt_content = f.read()
            if txt_content:
                txt_sentences = split_into_chunks(txt_content)
                txt_paragraphs = group_chunks_into_paragraphs(txt_sentences, size=3)
                for idx, para in enumerate(txt_paragraphs):
                    para_strip = para.strip()
                    if len(para_strip) < 30 or "===" in para_strip or "PAGE:" in para_strip:
                        continue
                    
                    full_text = f"[Source: Cubots Cleaned Data File]\n{para_strip}"
                    corpus_chunks.append({
                        "key": "cubots_data_cleaned_txt",
                        "url": "cubots_data_cleaned.txt",
                        "text": full_text,
                        "tokens": tokenize_text(full_text)
                    })
        except Exception as e:
            print(f"[Scraper] Error reading cleaned text file: {e}")
            
    # Load from crawled JSON knowledge
    for key, data in knowledge.items():
        url = data.get("url", "")
        content = data.get("content", "")
        if not content:
            continue
            
        raw_sentences = split_into_chunks(content)
        raw_paragraphs = group_chunks_into_paragraphs(raw_sentences, size=3)
        
        for idx, para in enumerate(raw_paragraphs):
            para_strip = para.strip()
            if len(para_strip) < 30:
                continue
                
            page_title = key.replace("_", " ").replace("-", " ").title()
            full_text = f"[Page: {page_title} | URL: {url}]\n{para_strip}"
            corpus_chunks.append({
                "key": key,
                "url": url,
                "text": full_text,
                "tokens": tokenize_text(full_text)
            })
            
    if not corpus_chunks:
        return "LOW_CONFIDENCE"
        
    # 3. Query Expansion
    search_tokens = expand_query(query, client)
    
    # 4. BM25 scoring
    corpus_tokens = [c["tokens"] for c in corpus_chunks]
    bm25 = BM25(corpus_tokens)
    
    scored_chunks = []
    for idx, chunk in enumerate(corpus_chunks):
        score = bm25.get_score(search_tokens, idx)
        # Apply title boost
        for term in search_tokens:
            if term in chunk["key"].lower():
                score += 2.0
                
        if score > 0.0:
            scored_chunks.append({
                "score": score,
                "chunk": chunk
            })
            
    if not scored_chunks:
        return "LOW_CONFIDENCE"
        
    # Check max score threshold for confidence check
    max_score = max(x["score"] for x in scored_chunks)
    if max_score < 0.5:
        return "LOW_CONFIDENCE"
        
    # Sort by score descending
    scored_chunks.sort(key=lambda x: x["score"], reverse=True)
    
    # Get top 10 chunks for reranking
    top_10 = [x["chunk"] for x in scored_chunks[:10]]
    
    # 5. LLM Reranking
    selected_chunks = rerank_chunks(query, top_10, client)
    
    # 6. Format Final Response
    context_blocks = []
    for chunk in selected_chunks:
        context_blocks.append(chunk["text"])
        
    return "\n---\n".join(context_blocks)
