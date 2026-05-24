"""Multi-source news ingestion and Claude-based sentiment scoring."""

import asyncio
import hashlib
import json
import logging
import time
from typing import Dict
from typing import List
from typing import Optional

import aiohttp
import feedparser
import anthropic

logger = logging.getLogger(__name__)

_SENTIMENT_SCORE_MAP = {
    "very_negative": -1.0,
    "negative": -0.5,
    "neutral": 0.0,
    "positive": 0.5,
    "very_positive": 1.0,
}

_IMPACT_WEIGHT_MAP = {
    "low": 1,
    "medium": 2,
    "high": 4,
}

_MAX_HEADLINES_BUFFER = 200
_RSS_POLL_INTERVAL_SECONDS = 90
_REDDIT_POLL_INTERVAL_SECONDS = 120
_COINGECKO_POLL_INTERVAL_SECONDS = 300
_SENTIMENT_BATCH_SIZE = 5
_NEWS_HEALTH_TIMEOUT_SECONDS = 600

_CLAUDE_SENTIMENT_SYSTEM_PROMPT = (
    "You are a cryptocurrency news sentiment classifier. For each headline, return a JSON array "
    "of objects with fields: \"headline\" (string, echoed back), \"sentiment\" (one of: "
    "\"very_negative\", \"negative\", \"neutral\", \"positive\", \"very_positive\"), \"impact\" "
    "(one of: \"low\", \"medium\", \"high\"), \"affected_symbols\" (array of ticker symbols "
    "mentioned, like [\"BTC\", \"ETH\", \"SOL\"]). "
    "IMPACT CALIBRATION: Most crypto headlines are LOW impact. "
    "Reserve 'high' ONLY for: exchange hacks, SEC enforcement actions, ETF approvals/rejections, "
    "major protocol exploits, network outages, and Fed rate decisions. "
    "Reserve 'medium' for: notable price movements (>5%), large institutional moves, regulatory "
    "announcements without enforcement. "
    "Default to 'low' for: price commentary, analyst opinions, partnership announcements, "
    "minor updates, opinion pieces, market summaries. When in doubt, use 'low'. "
    "affected_symbols MUST be [] for general market news or news not specific to a named coin. "
    "Only list a symbol if the headline explicitly names that coin or project. "
    "Return ONLY the JSON array, no other text, no markdown fences."
)

# Maps base currency to all names Claude might return for it in affected_symbols.
_COIN_ALIASES: dict = {
    "BTC": ["BTC", "Bitcoin"],
    "ETH": ["ETH", "Ethereum", "Ether"],
    "SOL": ["SOL", "Solana"],
    "XRP": ["XRP", "Ripple"],
    "DOGE": ["DOGE", "Dogecoin"],
    "ADA": ["ADA", "Cardano"],
    "AVAX": ["AVAX", "Avalanche"],
    "MATIC": ["MATIC", "Polygon"],
    "DOT": ["DOT", "Polkadot"],
    "LINK": ["LINK", "Chainlink"],
}

_REDDIT_USER_AGENT = "crypto-scalper-bot/1.0"


class NewsFeed:
    """Polls RSS feeds, Reddit, and CoinGecko, then scores headlines via Claude."""

    def __init__(self, config) -> None:
        """Initialize the news feed.

        Args:
            config: Bot configuration with anthropic_api_key and news source settings.
        """
        self.config = config
        self._headlines: List[Dict] = []
        self._scored_headlines: Dict[str, Dict] = {}
        self._trending_symbols: List[str] = []
        self._trending_updated_at: float = 0.0
        self._last_successful_update: Dict[str, float] = {
            "rss": 0.0,
            "reddit": 0.0,
            "coingecko": 0.0,
        }
        self._anthropic_client = anthropic.Anthropic(api_key=config.anthropic_api_key)
        self._seen_urls: set = set()
        self._background_tasks: List[asyncio.Task] = []

    async def start(self) -> None:
        """Launch background polling tasks for all news sources."""
        rss_task = asyncio.create_task(self._poll_rss_loop())
        reddit_task = asyncio.create_task(self._poll_reddit_loop())
        coingecko_task = asyncio.create_task(self._poll_coingecko_loop())
        self._background_tasks = [rss_task, reddit_task, coingecko_task]
        logger.info("NewsFeed background tasks started")

    async def stop(self) -> None:
        """Cancel all background polling tasks."""
        for task in self._background_tasks:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._background_tasks = []

    def get_sentiment_score(self, symbol: str, lookback_minutes: int = 15) -> float:
        """Weighted average sentiment for headlines affecting this symbol.

        Maps sentiment to: very_negative=-1, negative=-0.5, neutral=0,
        positive=0.5, very_positive=1. Weighted by impact: low=1, medium=2, high=4.

        Args:
            symbol: Trading pair like 'BTC-USD'. Base currency extracted automatically.
            lookback_minutes: How far back to search for relevant headlines.

        Returns:
            Float in [-1.0, 1.0]. Returns 0.0 if no relevant scored headlines.
        """
        base_currency = symbol.split("-")[0]
        aliases = _COIN_ALIASES.get(base_currency, [base_currency])
        cutoff_time = time.time() - lookback_minutes * 60.0
        total_weighted_score = 0.0
        total_weight = 0.0
        headlines_considered = 0

        for url_hash, scored in self._scored_headlines.items():
            timestamp = scored.get("timestamp", 0.0)
            if timestamp < cutoff_time:
                continue

            affected_symbols = scored.get("affected_symbols", [])
            if not affected_symbols:
                continue
            is_relevant = any(alias in affected_symbols for alias in aliases)
            if not is_relevant:
                continue

            headlines_considered = headlines_considered + 1
            sentiment_label = scored.get("sentiment", "neutral")
            impact_label = scored.get("impact", "low")
            score = _SENTIMENT_SCORE_MAP.get(sentiment_label, 0.0)
            weight = float(_IMPACT_WEIGHT_MAP.get(impact_label, 1))
            total_weighted_score = total_weighted_score + score * weight
            total_weight = total_weight + weight

        if total_weight == 0.0:
            final_score = 0.0
        else:
            final_score = float(total_weighted_score / total_weight)

        logger.debug(
            "SENTIMENT: symbol=%s headlines_considered=%d raw_score=%.3f threshold=-0.300",
            symbol,
            headlines_considered,
            final_score,
        )
        return final_score

    def has_high_impact_news(self, symbol: str, lookback_minutes: int = 5) -> bool:
        """Check if any high-impact news specific to this symbol appeared recently.

        General crypto news (empty affected_symbols) is never treated as high-impact
        for a specific symbol — only headlines that explicitly name the coin trigger this.

        Args:
            symbol: Trading pair.
            lookback_minutes: Window to search.

        Returns:
            True if any high-impact headline naming this coin was scored in the window.
        """
        base_currency = symbol.split("-")[0]
        aliases = _COIN_ALIASES.get(base_currency, [base_currency])
        cutoff_time = time.time() - lookback_minutes * 60.0

        for url_hash, scored in self._scored_headlines.items():
            timestamp = scored.get("timestamp", 0.0)
            if timestamp < cutoff_time:
                continue

            affected_symbols = scored.get("affected_symbols", [])
            if not affected_symbols:
                continue
            is_relevant = any(alias in affected_symbols for alias in aliases)
            if not is_relevant:
                continue

            is_high_impact = scored.get("impact", "low") == "high"
            if is_high_impact:
                age_minutes = (time.time() - timestamp) / 60.0
                logger.info(
                    "HIGH_IMPACT_NEWS: '%s' source=%s tagged_symbols=%s age_minutes=%.1f",
                    scored.get("headline", ""),
                    scored.get("source", "unknown"),
                    affected_symbols,
                    age_minutes,
                )
                return True

        return False

    def is_trending(self, symbol: str) -> bool:
        """Check if the symbol's base currency is in CoinGecko trending.

        Use as an anti-signal — avoid entries when the coin is trending.
        Trending data expires after 1 hour.

        Args:
            symbol: Trading pair.

        Returns:
            True if the base currency appeared in CoinGecko trending in the last hour.
        """
        base_currency = symbol.split("-")[0]
        trending_age_seconds = time.time() - self._trending_updated_at
        data_is_stale = trending_age_seconds > 3600.0
        if data_is_stale:
            return False

        return base_currency in self._trending_symbols

    def is_healthy(self) -> bool:
        """Check if at least one source has updated in the last 10 minutes.

        Returns:
            True if at least one source updated within _NEWS_HEALTH_TIMEOUT_SECONDS.
        """
        now = time.time()
        for source, last_update in self._last_successful_update.items():
            age_seconds = now - last_update
            if age_seconds < _NEWS_HEALTH_TIMEOUT_SECONDS:
                return True
        return False

    async def _poll_rss_loop(self) -> None:
        """Continuously poll RSS feeds every _RSS_POLL_INTERVAL_SECONDS seconds."""
        while True:
            try:
                await self._fetch_all_rss()
                self._last_successful_update["rss"] = time.time()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.error("RSS polling error: %s", exc)
            await asyncio.sleep(_RSS_POLL_INTERVAL_SECONDS)

    async def _fetch_all_rss(self) -> None:
        """Fetch and parse all configured RSS feeds."""
        import yaml
        from pathlib import Path
        yaml_path = Path(__file__).parent.parent / "config.yaml"
        with open(yaml_path, "r") as f:
            yaml_data = yaml.safe_load(f)
        rss_feeds = yaml_data.get("rss_feeds", [])

        new_headlines = []
        for feed_url in rss_feeds:
            try:
                parsed = feedparser.parse(feed_url)
                for entry in parsed.entries:
                    entry_url = entry.get("link", "")
                    url_hash = hashlib.sha256(entry_url.encode()).hexdigest()
                    already_seen = url_hash in self._seen_urls
                    if already_seen:
                        continue
                    self._seen_urls.add(url_hash)
                    title = entry.get("title", "")
                    published_timestamp = time.time()
                    new_headlines.append({
                        "url_hash": url_hash,
                        "headline": title,
                        "source": "rss",
                        "feed_url": feed_url,
                        "timestamp": published_timestamp,
                    })
            except Exception as exc:
                logger.error("Error fetching RSS feed %s: %s", feed_url, exc)

        self._add_headlines(new_headlines)
        await self._score_new_headlines(new_headlines)

    async def _poll_reddit_loop(self) -> None:
        """Continuously poll Reddit every _REDDIT_POLL_INTERVAL_SECONDS seconds."""
        while True:
            try:
                await self._fetch_all_reddit()
                self._last_successful_update["reddit"] = time.time()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.error("Reddit polling error: %s", exc)
            await asyncio.sleep(_REDDIT_POLL_INTERVAL_SECONDS)

    async def _fetch_all_reddit(self) -> None:
        """Fetch recent posts from all configured subreddits."""
        import yaml
        from pathlib import Path
        yaml_path = Path(__file__).parent.parent / "config.yaml"
        with open(yaml_path, "r") as f:
            yaml_data = yaml.safe_load(f)
        subreddits = yaml_data.get("reddit_subreddits", [])

        new_headlines = []
        headers = {"User-Agent": _REDDIT_USER_AGENT}
        async with aiohttp.ClientSession(headers=headers) as session:
            for subreddit in subreddits:
                try:
                    url = f"https://www.reddit.com/r/{subreddit}/new.json?limit=25"
                    async with session.get(url) as resp:
                        if resp.status != 200:
                            logger.warning(
                                "Reddit %s returned status %d", subreddit, resp.status
                            )
                            continue
                        data = await resp.json()
                        posts = data.get("data", {}).get("children", [])
                        for post in posts:
                            post_data = post.get("data", {})
                            post_id = post_data.get("id", "")
                            url_hash = hashlib.sha256(post_id.encode()).hexdigest()
                            already_seen = url_hash in self._seen_urls
                            if already_seen:
                                continue
                            self._seen_urls.add(url_hash)
                            title = post_data.get("title", "")
                            created_utc = float(post_data.get("created_utc", time.time()))
                            new_headlines.append({
                                "url_hash": url_hash,
                                "headline": title,
                                "source": "reddit",
                                "subreddit": subreddit,
                                "upvotes": post_data.get("ups", 0),
                                "comment_count": post_data.get("num_comments", 0),
                                "timestamp": created_utc,
                            })
                except Exception as exc:
                    logger.error("Error fetching r/%s: %s", subreddit, exc)

        self._add_headlines(new_headlines)
        await self._score_new_headlines(new_headlines)

    async def _poll_coingecko_loop(self) -> None:
        """Continuously poll CoinGecko trending every _COINGECKO_POLL_INTERVAL_SECONDS."""
        while True:
            try:
                await self._fetch_coingecko_trending()
                self._last_successful_update["coingecko"] = time.time()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.error("CoinGecko polling error: %s", exc)
            await asyncio.sleep(_COINGECKO_POLL_INTERVAL_SECONDS)

    async def _fetch_coingecko_trending(self) -> None:
        """Fetch trending coins from CoinGecko and update the trending list."""
        url = "https://api.coingecko.com/api/v3/search/trending"
        async with aiohttp.ClientSession() as session:
            async with session.get(url) as resp:
                if resp.status != 200:
                    logger.warning("CoinGecko trending returned status %d", resp.status)
                    return
                data = await resp.json()
                trending_coins = data.get("coins", [])
                trending_symbols = []
                for coin_entry in trending_coins:
                    item = coin_entry.get("item", {})
                    symbol = item.get("symbol", "").upper()
                    if symbol:
                        trending_symbols.append(symbol)
                self._trending_symbols = trending_symbols
                self._trending_updated_at = time.time()
                logger.info("CoinGecko trending updated: %s", trending_symbols)

    async def _score_new_headlines(self, new_headlines: List[Dict]) -> None:
        """Send unseen headlines to Claude for sentiment scoring in batches.

        Args:
            new_headlines: List of headline dicts with 'url_hash' and 'headline' keys.
        """
        unscored = []
        for headline_data in new_headlines:
            url_hash = headline_data["url_hash"]
            already_scored = url_hash in self._scored_headlines
            if not already_scored:
                unscored.append(headline_data)

        if len(unscored) == 0:
            return

        batch_start = 0
        while batch_start < len(unscored):
            batch_end = batch_start + _SENTIMENT_BATCH_SIZE
            batch = unscored[batch_start:batch_end]
            batch_start = batch_end

            headline_texts = [h["headline"] for h in batch]
            try:
                scored_results = await self._call_claude_sentiment(headline_texts)
                for scored_item in scored_results:
                    matched_headline = self._find_headline_by_text(batch, scored_item["headline"])
                    if matched_headline is not None:
                        url_hash = matched_headline["url_hash"]
                        timestamp = matched_headline.get("timestamp", time.time())
                        self._scored_headlines[url_hash] = {
                            "headline": scored_item["headline"],
                            "sentiment": scored_item.get("sentiment", "neutral"),
                            "impact": scored_item.get("impact", "low"),
                            "affected_symbols": scored_item.get("affected_symbols", []),
                            "timestamp": timestamp,
                        }
            except Exception as exc:
                logger.error("Claude sentiment scoring error: %s", exc)
                for headline_data in batch:
                    url_hash = headline_data["url_hash"]
                    self._scored_headlines[url_hash] = {
                        "headline": headline_data["headline"],
                        "sentiment": "neutral",
                        "impact": "low",
                        "affected_symbols": [],
                        "timestamp": headline_data.get("timestamp", time.time()),
                    }

    async def _call_claude_sentiment(self, headlines: List[str]) -> List[Dict]:
        """Send headlines to Claude and return parsed sentiment results.

        Args:
            headlines: List of headline strings to score.

        Returns:
            List of scored dicts with headline, sentiment, impact, affected_symbols.

        Raises:
            ValueError: If the response contains no parseable JSON array.
        """
        user_message = json.dumps(headlines)
        response = self._anthropic_client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=4000,
            temperature=0,
            system=_CLAUDE_SENTIMENT_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        )
        raw_text = response.content[0].text.strip()

        # Strip markdown fences if present
        text = raw_text
        if text.startswith("```"):
            lines = text.split("\n")
            end_fence_present = lines[-1].strip().startswith("```")
            if end_fence_present:
                text = "\n".join(lines[1:-1])
            else:
                text = "\n".join(lines[1:])
            text = text.strip()

        # Extract the JSON array, ignoring any preamble or trailing commentary
        start = text.find("[")
        end = text.rfind("]")
        if start == -1 or end == -1:
            logger.error(
                "Claude sentiment: no JSON array in response: %s", raw_text[:500]
            )
            raise ValueError(f"No JSON array found in response: {raw_text[:200]}")

        json_text = text[start : end + 1]
        try:
            parsed = json.loads(json_text)
        except json.JSONDecodeError as exc:
            logger.error(
                "Claude sentiment: JSON parse failed (%s). Raw response: %s",
                exc,
                raw_text[:500],
            )
            raise
        if len(parsed) < len(headlines):
            logger.warning(
                "Claude sentiment: response has %d items for %d headlines — "
                "possible truncation (max_tokens=%d)",
                len(parsed),
                len(headlines),
                4000,
            )
        return parsed

    def _add_headlines(self, new_headlines: List[Dict]) -> None:
        """Add new headlines to the in-memory buffer, keeping up to the max size.

        Args:
            new_headlines: New headline dicts to append.
        """
        self._headlines.extend(new_headlines)
        if len(self._headlines) > _MAX_HEADLINES_BUFFER:
            excess = len(self._headlines) - _MAX_HEADLINES_BUFFER
            self._headlines = self._headlines[excess:]

    def _find_headline_by_text(
        self, headlines: List[Dict], text: str
    ) -> Optional[Dict]:
        """Find a headline dict by matching the headline text.

        Args:
            headlines: List of headline dicts.
            text: Headline text to match.

        Returns:
            The matching dict, or None if not found.
        """
        for h in headlines:
            if h["headline"] == text:
                return h
        return None
