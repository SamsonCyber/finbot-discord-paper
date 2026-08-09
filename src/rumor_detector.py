"""
Rumor Detector & BS Filter — Deep intelligence extraction from social data.

Two layers:
1. RUMOR DETECTOR — Identifies potential deal rumors, M&A whispers, insider
   signals, regulatory moves, and catalyst hints from tweet language patterns.
   Classifies by rumor type and extracts the specific claim.

2. BS DETECTION — Credibility scoring that separates signal from noise.
   A verified analyst with 500 likes hinting at a deal = high confidence.
   A 2-follower rando "confirming" a buyout = flagged as unverified.
   Cross-references multiple sources: if 3+ credible accounts independently
   mention the same rumor, confidence multiplies (corroboration effect).
"""

import re
from datetime import datetime, timezone
from typing import Optional


# ═══════════════════════════════════════════════════════
#  RUMOR DETECTION PATTERNS
# ═══════════════════════════════════════════════════════

RUMOR_PATTERNS = {
    # ─── M&A / Deals ───
    "acquisition": {
        "patterns": [
            r'(?i)(acqui(re|sition|ring)|buy(ing|out)|purchas(e|ing))\s+(of|by|from)?\s*\$?\w+',
            r'(?i)(takeover|take\s*over)\s+(bid|offer|target|rumor)',
            r'(?i)in\s+(talks|negotiations|discussions)\s+(to|with|about|for)',
            r'(?i)(merger|merg(e|ing))\s+(with|between|talks|rumor)',
            r'(?i)(deal|agreement)\s+(announced|rumor|close|imminent|pending)',
        ],
        "severity": "high",
        "category": "M&A",
    },
    "insider_activity": {
        "patterns": [
            r'(?i)(insider|ceo|cfo|director|officer)\s+(buy|bought|purchas|accumul|load)',
            r'(?i)(13d|13f|schedule\s*13|beneficial\s*ownership)',
            r'(?i)(form\s*4|sec\s*filing)\s*(show|reveal|indicate)',
            r'(?i)(insider|executive)\s+(sell|sold|dump)',
            r'(?i)stake\s+(increas|decreas|disclos|report)',
        ],
        "severity": "high",
        "category": "Insider",
    },
    "partnership": {
        "patterns": [
            r'(?i)(partner(ship|ing|ed)|collaborat|joint\s*venture|jv)\s+(with|between|announced)',
            r'(?i)(signed|secured|landed|won)\s+(a\s+)?(contract|deal|agreement|partnership)',
            r'(?i)(strategic|exclusive)\s+(partnership|alliance|agreement|deal)',
        ],
        "severity": "medium",
        "category": "Partnership",
    },
    "regulatory": {
        "patterns": [
            r'(?i)(fda|sec|ftc|doj|fcc)\s+(approv|reject|investigat|probe|review|clear)',
            r'(?i)(regulatory|regulat)\s+(approv|clear|hurdle|concern|risk)',
            r'(?i)(patent|ip)\s+(grant|approv|infring|lawsuit|settl)',
            r'(?i)(ban|restrict|sanction|tariff)\s+(on|against|target)',
        ],
        "severity": "high",
        "category": "Regulatory",
    },
    "financing": {
        "patterns": [
            r'(?i)(offering|dilut|shelf\s*registr|secondary|ipo|spac)',
            r'(?i)(debt|bond|credit)\s+(offering|issu|rating|downgrad|upgrad)',
            r'(?i)(buyback|repurchas|dividend)\s+(announce|increas|special|program)',
            r'(?i)(raise|raising|raised)\s+\$?\d+\s*(million|billion|m|b)',
        ],
        "severity": "medium",
        "category": "Financing",
    },
    "product_launch": {
        "patterns": [
            r'(?i)(launch|releas|unveil|announc|reveal)\s+(new|next\s*gen|updated|flagship)',
            r'(?i)(product|service|platform|feature)\s+(launch|release|rollout|debut)',
            r'(?i)(breakthrough|game\s*chang|disrupt|revolutionary)\s+(product|tech|platform)',
        ],
        "severity": "medium",
        "category": "Product",
    },
    "source_claim": {
        "patterns": [
            r'(?i)(source|sources)\s+(say|tell|confirm|indicate|report|suggest|reveal)',
            r'(?i)(hearing|heard)\s+(that|from|about)',
            r'(?i)(according\s+to|per)\s+(sources|people\s+familiar|insiders|those\s+close)',
            r'(?i)(reportedly|allegedly|rumor\s*(has\s+it|is|ed)|whisper)',
            r'(?i)(i\'?m\s+told|been\s+told|word\s+is|word\s+on\s+the\s+street)',
            r'(?i)(unconfirmed|developing|breaking)',
        ],
        "severity": "high",
        "category": "Source Claim",
    },
    "price_target": {
        "patterns": [
            r'(?i)(price\s*target|pt|target\s*price)\s*(of|at|to|:)?\s*\$?\d+',
            r'(?i)(upgrad|downgrad|initiat|reiterat)\s*(to|at|with)?\s*(buy|sell|hold|outperform|underperform)',
            r'(?i)(analyst|wall\s*street|rating|coverage)\s*(upgrad|downgrad|initiat|start)',
        ],
        "severity": "medium",
        "category": "Analyst",
    },
    "short_squeeze": {
        "patterns": [
            r'(?i)(short\s*squeeze|squeeze\s*potential|shorts?\s*(cover|trap))',
            r'(?i)(short\s*interest|si|ctb|cost\s*to\s*borrow)\s*(spike|increas|at|over)\s*\d+',
            r'(?i)(heavily?\s*short|most\s*short|short\s*float)\s*(stock|name|over)\s*\d+',
        ],
        "severity": "medium",
        "category": "Short Squeeze",
    },
}

# Words that indicate uncertainty vs. confidence
HEDGE_WORDS = {
    'maybe', 'might', 'could', 'possibly', 'perhaps', 'speculation',
    'speculative', 'unconfirmed', 'alleged', 'if true', 'rumored',
    'not confirmed', 'take with grain of salt', 'grain of salt', 'dyor',
}

CONVICTION_WORDS = {
    'confirmed', 'announced', 'official', 'breaking', 'just in',
    'verified', 'sources confirm', 'deal done', 'signed', 'closed',
    'breaking news', 'exclusive', 'first reported',
}


# ═══════════════════════════════════════════════════════
#  BS DETECTION / CREDIBILITY ENGINE
# ═══════════════════════════════════════════════════════

class CredibilityTier:
    """Account credibility classification."""
    INSTITUTIONAL = "institutional"   # Known firms, analysts, journalists
    HIGH = "high"                     # Verified + high engagement
    MEDIUM = "medium"                 # Verified or moderate engagement
    LOW = "low"                       # Unverified, low engagement
    SUSPECT = "suspect"              # Likely bot/spam/pump

# Known credible finance accounts (partial list, expandable)
KNOWN_CREDIBLE = {
    '@unusual_whales', '@dikiycpa', '@gaborheadlines', '@dlobo',
    '@zaborheadlines', '@firstsquawk', '@wallstjesus', '@jimcramer',
    '@carlquintanilla', '@bloombergtv', '@cnbc', '@reuters',
    '@business', '@wsj', '@ftfinancenews', '@baraborosa',
    '@derivativepath', '@spotgamma', '@tradytics', '@flowsquawk',
}

# Known pump/scam patterns
PUMP_PATTERNS = [
    r'(?i)100x|1000x|10000x',
    r'(?i)guaranteed\s+(return|profit|moon)',
    r'(?i)next\s+(gme|amc|moass)',
    r'(?i)life\s*chang(ing|er)',
    r'(?i)retire\s+(early|rich|off\s+this)',
    r'(?i)trust\s+me\s+bro',
    r'(?i)financial\s+freedom\s+with',
    r'(?i)(🚀){3,}',  # Rocket spam
    r'(?i)nfa\s+but\s+definitely\s+buy',
]


def _classify_account(tweet: dict) -> str:
    """Classify account credibility tier based on available signals."""
    handle = tweet.get("handle", "").lower()
    verified = tweet.get("verified", False)
    likes = tweet.get("likes", 0)
    retweets = tweet.get("retweets", 0)
    text = tweet.get("text", "")

    # Check known credible list
    if handle in KNOWN_CREDIBLE:
        return CredibilityTier.INSTITUTIONAL

    # Check for pump patterns
    for pattern in PUMP_PATTERNS:
        if re.search(pattern, text):
            return CredibilityTier.SUSPECT

    # Engagement-based classification
    # High engagement = bigger account (proxy for follower count)
    total_engagement = likes + retweets

    if verified and total_engagement >= 50:
        return CredibilityTier.INSTITUTIONAL
    elif verified and total_engagement >= 10:
        return CredibilityTier.HIGH
    elif verified:
        return CredibilityTier.MEDIUM
    elif total_engagement >= 20:
        return CredibilityTier.MEDIUM
    elif total_engagement >= 3:
        return CredibilityTier.LOW
    else:
        # Zero or near-zero engagement, unverified = suspect
        # Unless the tweet is very recent (< few minutes old)
        return CredibilityTier.LOW


def _bs_score(tweet: dict) -> dict:
    """Calculate BS (bullshit) probability for a tweet.

    Returns:
        {
            "credibility_tier": "high",
            "bs_probability": 0.15,  # 0 = definitely real, 1 = definitely BS
            "flags": ["unverified_source_claim", ...],
            "trust_factors": ["verified_account", "high_engagement", ...],
        }
    """
    tier = _classify_account(tweet)
    text = tweet.get("text", "")
    verified = tweet.get("verified", False)
    likes = tweet.get("likes", 0)
    flags = []
    trust_factors = []
    bs_prob = 0.5  # Start neutral

    # ─── Trust boosters ───
    if verified:
        bs_prob -= 0.15
        trust_factors.append("verified_account")

    if likes >= 50:
        bs_prob -= 0.15
        trust_factors.append("high_engagement")
    elif likes >= 10:
        bs_prob -= 0.1
        trust_factors.append("moderate_engagement")

    if tweet.get("handle", "").lower() in KNOWN_CREDIBLE:
        bs_prob -= 0.25
        trust_factors.append("known_credible_source")

    # Conviction language
    if any(w in text.lower() for w in CONVICTION_WORDS):
        bs_prob -= 0.05
        trust_factors.append("conviction_language")

    # Links to sources (SEC filings, press releases)
    if re.search(r'sec\.gov|prnewswire|businesswire|globe.*newswire', text.lower()):
        bs_prob -= 0.2
        trust_factors.append("links_official_source")

    # ─── BS indicators ───
    if tier == CredibilityTier.SUSPECT:
        bs_prob += 0.3
        flags.append("suspected_pump_account")

    if not verified and likes < 3:
        bs_prob += 0.15
        flags.append("low_credibility_account")

    # Making big claims without evidence
    has_rumor = any(
        re.search(p, text) for cat in RUMOR_PATTERNS.values()
        for p in cat["patterns"]
    )
    if has_rumor and not verified and likes < 5:
        bs_prob += 0.2
        flags.append("unverified_source_claim")

    # Hedge words = at least they're honest about uncertainty
    if any(w in text.lower() for w in HEDGE_WORDS):
        bs_prob -= 0.05
        trust_factors.append("acknowledges_uncertainty")

    # ALL CAPS excitement
    upper_ratio = sum(1 for c in text if c.isupper()) / max(len(text), 1)
    if upper_ratio > 0.6 and len(text) > 20:
        bs_prob += 0.1
        flags.append("excessive_caps")

    # Excessive emojis
    emoji_count = len(re.findall(r'[\U0001f300-\U0001f9ff]', text))
    if emoji_count > 5:
        bs_prob += 0.1
        flags.append("emoji_spam")

    # Clamp
    bs_prob = max(0.0, min(1.0, bs_prob))

    return {
        "credibility_tier": tier,
        "bs_probability": round(bs_prob, 2),
        "flags": flags,
        "trust_factors": trust_factors,
    }


# ═══════════════════════════════════════════════════════
#  RUMOR EXTRACTION
# ═══════════════════════════════════════════════════════

def _detect_rumors(tweet: dict) -> list:
    """Detect rumor patterns in a tweet and classify them."""
    text = tweet.get("text", "")
    rumors = []

    for rumor_type, config in RUMOR_PATTERNS.items():
        for pattern in config["patterns"]:
            match = re.search(pattern, text)
            if match:
                # Extract the specific claim
                start = max(0, match.start() - 30)
                end = min(len(text), match.end() + 50)
                context = text[start:end].strip()

                # Determine confidence based on language
                has_hedge = any(w in text.lower() for w in HEDGE_WORDS)
                has_conviction = any(w in text.lower() for w in CONVICTION_WORDS)

                if has_conviction:
                    confidence = "confirmed"
                elif has_hedge:
                    confidence = "speculative"
                else:
                    confidence = "unconfirmed"

                rumors.append({
                    "type": rumor_type,
                    "category": config["category"],
                    "severity": config["severity"],
                    "matched_text": context,
                    "confidence": confidence,
                })
                break  # One match per category per tweet

    return rumors


# ═══════════════════════════════════════════════════════
#  CORROBORATION ENGINE
# ═══════════════════════════════════════════════════════

def _find_corroboration(rumors_by_tweet: list) -> list:
    """Find rumors mentioned by multiple independent credible sources.

    If 3+ credible accounts independently mention the same type of rumor,
    corroboration score multiplies. This is the "if a bigger account is
    hinting yes" detection.
    """
    # Group rumors by category
    category_sources = {}  # category -> [(tweet, rumor, bs_info), ...]

    for item in rumors_by_tweet:
        tweet = item["tweet"]
        bs_info = item["bs_info"]

        for rumor in item["rumors"]:
            cat = rumor["category"]
            if cat not in category_sources:
                category_sources[cat] = []
            category_sources[cat].append({
                "handle": tweet.get("handle", ""),
                "user": tweet.get("user", "Unknown"),
                "verified": tweet.get("verified", False),
                "credibility_tier": bs_info["credibility_tier"],
                "bs_probability": bs_info["bs_probability"],
                "rumor": rumor,
                "likes": tweet.get("likes", 0),
                "text_preview": tweet.get("text", "")[:150],
            })

    # Analyze corroboration
    corroborated = []
    for category, sources in category_sources.items():
        # Deduplicate by handle
        unique_handles = set()
        unique_sources = []
        for s in sources:
            if s["handle"] not in unique_handles:
                unique_handles.add(s["handle"])
                unique_sources.append(s)

        # Count credible sources (not suspect/low)
        credible_sources = [
            s for s in unique_sources
            if s["credibility_tier"] in (CredibilityTier.INSTITUTIONAL, CredibilityTier.HIGH, CredibilityTier.MEDIUM)
        ]

        # Corroboration scoring
        n_total = len(unique_sources)
        n_credible = len(credible_sources)

        if n_credible >= 3:
            corroboration_level = "STRONG"
            confidence_boost = 0.3
        elif n_credible >= 2:
            corroboration_level = "MODERATE"
            confidence_boost = 0.15
        elif n_credible == 1 and credible_sources[0]["credibility_tier"] == CredibilityTier.INSTITUTIONAL:
            corroboration_level = "SINGLE_CREDIBLE"
            confidence_boost = 0.1
        elif n_total >= 2:
            corroboration_level = "WEAK"
            confidence_boost = 0.0
        else:
            corroboration_level = "UNVERIFIED"
            confidence_boost = -0.1

        # Avg BS probability (lower = more trustworthy)
        avg_bs = sum(s["bs_probability"] for s in unique_sources) / len(unique_sources)
        adjusted_bs = max(0, avg_bs - confidence_boost)

        corroborated.append({
            "category": category,
            "corroboration_level": corroboration_level,
            "total_sources": n_total,
            "credible_sources": n_credible,
            "adjusted_bs_probability": round(adjusted_bs, 2),
            "sources": [
                {
                    "handle": s["handle"],
                    "user": s["user"],
                    "verified": s["verified"],
                    "tier": s["credibility_tier"],
                    "bs_probability": s["bs_probability"],
                    "text_preview": s["text_preview"],
                    "likes": s["likes"],
                }
                for s in sorted(unique_sources, key=lambda x: x["bs_probability"])[:5]
            ],
            "severity": sources[0]["rumor"]["severity"],
        })

    # Sort by corroboration strength
    level_order = {"STRONG": 0, "MODERATE": 1, "SINGLE_CREDIBLE": 2, "WEAK": 3, "UNVERIFIED": 4}
    corroborated.sort(key=lambda x: level_order.get(x["corroboration_level"], 5))

    return corroborated


# ═══════════════════════════════════════════════════════
#  MAIN ANALYSIS FUNCTION
# ═══════════════════════════════════════════════════════

def analyze_rumors(ticker: str, raw_data: dict) -> dict:
    """Full rumor detection + BS filtering pipeline.

    Args:
        ticker: Stock ticker
        raw_data: Output from get_cashtag_tweets()

    Returns:
        Complete rumor intelligence report
    """
    tweets = raw_data.get("tweets", [])
    if not tweets:
        return {
            "ticker": ticker,
            "rumors_detected": False,
            "rumor_count": 0,
            "rumors": [],
            "corroboration": [],
            "bs_summary": {},
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

    # Step 1: Run BS detection on all tweets
    for tweet in tweets:
        tweet["_bs"] = _bs_score(tweet)

    # Step 2: Detect rumors in each tweet
    rumors_by_tweet = []
    all_rumors = []

    for tweet in tweets:
        rumors = _detect_rumors(tweet)
        if rumors:
            rumors_by_tweet.append({
                "tweet": tweet,
                "rumors": rumors,
                "bs_info": tweet["_bs"],
            })
            all_rumors.extend(rumors)

    # Step 3: Find corroboration across sources
    corroboration = _find_corroboration(rumors_by_tweet) if rumors_by_tweet else []

    # Step 4: BS summary across all tweets
    bs_scores = [t["_bs"]["bs_probability"] for t in tweets]
    tiers = [t["_bs"]["credibility_tier"] for t in tweets]

    bs_summary = {
        "avg_bs_probability": round(sum(bs_scores) / len(bs_scores), 2),
        "institutional": tiers.count(CredibilityTier.INSTITUTIONAL),
        "high_credibility": tiers.count(CredibilityTier.HIGH),
        "medium_credibility": tiers.count(CredibilityTier.MEDIUM),
        "low_credibility": tiers.count(CredibilityTier.LOW),
        "suspect": tiers.count(CredibilityTier.SUSPECT),
        "total_analyzed": len(tweets),
    }

    # Step 5: Build rumor details (top rumors sorted by credibility)
    rumor_details = []
    seen_categories = set()
    for item in sorted(rumors_by_tweet, key=lambda x: x["bs_info"]["bs_probability"]):
        tweet = item["tweet"]
        for rumor in item["rumors"]:
            cat = rumor["category"]
            if cat in seen_categories:
                continue  # Show best source per category
            seen_categories.add(cat)

            rumor_details.append({
                "category": rumor["category"],
                "type": rumor["type"],
                "severity": rumor["severity"],
                "confidence": rumor["confidence"],
                "claim": rumor["matched_text"],
                "source": {
                    "user": tweet.get("user", "Unknown"),
                    "handle": tweet.get("handle", ""),
                    "verified": tweet.get("verified", False),
                    "credibility_tier": tweet["_bs"]["credibility_tier"],
                    "bs_probability": tweet["_bs"]["bs_probability"],
                    "likes": tweet.get("likes", 0),
                },
                "full_text": tweet.get("text", "")[:300],
                "flags": tweet["_bs"]["flags"],
                "trust_factors": tweet["_bs"]["trust_factors"],
            })

    # Step 6: Generate headline
    if corroboration and corroboration[0]["corroboration_level"] in ("STRONG", "MODERATE"):
        top = corroboration[0]
        headline = f"CORROBORATED {top['category'].upper()} rumor — {top['credible_sources']} credible sources"
    elif rumor_details:
        top = rumor_details[0]
        headline = f"{top['category']} signal from {top['source']['credibility_tier']} source"
        if top["source"]["bs_probability"] > 0.6:
            headline += " (LOW CONFIDENCE — likely noise)"
    else:
        headline = "No actionable rumors detected"

    # Clean up internal fields
    for tweet in tweets:
        tweet.pop("_bs", None)

    return {
        "ticker": ticker,
        "headline": headline,
        "rumors_detected": len(rumor_details) > 0,
        "rumor_count": len(rumor_details),
        "rumors": rumor_details,
        "corroboration": corroboration,
        "bs_summary": bs_summary,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
