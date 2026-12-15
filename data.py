"""Seeded synthetic dataset generator for Smart Content Discovery Engine (NEXATHON 2026)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import random
import numpy as np

TOPICS: list[str] = [
    "cricket",
    "tech",
    "gaming",
    "food",
    "travel",
    "fitness",
    "music",
    "finance",
]

TOPIC_TAGS: dict[str, list[str]] = {
    "cricket": ["sports", "psl", "ipl", "t20", "batting", "bowling"],
    "tech": ["ai", "coding", "software", "python", "cloud", "ml"],
    "gaming": ["esports", "valorant", "rpg", "fps", "pcgaming", "streaming"],
    "food": ["cooking", "recipes", "streetfood", "biryani", "coffee", "baking"],
    "travel": ["mountains", "backpacking", "flights", "tourism", "beaches", "adventure"],
    "fitness": ["workout", "gym", "running", "nutrition", "cardio", "strength"],
    "music": ["indie", "hiphop", "guitar", "concerts", "lofi", "playlists"],
    "finance": ["investing", "stocks", "crypto", "budgeting", "fintech", "markets"],
}

# Fixed reference UTC timestamp so dataset age and recency scores are deterministic across runs.
REFERENCE_NOW_ISO: str = "2026-12-15T11:00:00Z"
REFERENCE_NOW: datetime = datetime(2026, 12, 15, 11, 0, 0, tzinfo=timezone.utc)

TOPIC_TITLES: dict[str, list[str]] = {
    "cricket": [
        "PSL final highlights",
        "Last over yorker masterclass",
        "T20 World Cup squad breakdown",
        "Lahore vs Karachi derby preview",
        "IPL auction sleeper picks",
        "Spin bowling grip and drift guide",
        "Powerplay batting strike rate stats",
        "Test match fifth day thriller",
        "Young fast bowler pace analysis",
        "Champions Trophy pitch report",
        "PSL opening ceremony recap",
        "Wicketkeeper reflex catches compilation",
        "Death overs bowling variations",
        "Domestic cricket rising stars",
        "ODI series decider post match review",
        "Swing bowling in overcast conditions",
        "PSL final highlights",
        "IPL playoff race scenarios",
        "Fantasy cricket captain picks",
        "Classic Ashes rivalry moments",
        "Under-19 cricket world cup talent",
        "Reverse sweep technique breakdown",
        "Stadium atmosphere in Multan",
        "Cricket bat weight and balance guide",
        "Super over dramatic finishes",
        "Left-arm pace angle advantage",
        "T20 franchise league tactics",
        "All-rounder impact rankings",
        "Historic World Cup chase memories",
        "Fitness drills for fast bowlers",
    ],
    "tech": [
        "Local LLM inference on CPU",
        "Python async patterns explained",
        "Building semantic search with embeddings",
        "FastAPI production checklist",
        "Kubernetes autoscaling deep dive",
        "AI coding assistants benchmark",
        "Zero-downtime database migrations",
        "Transformer attention visualised",
        "Linux container security essentials",
        "Vector database indexing comparison",
        "Clean software architecture principles",
        "Distributed caching with Redis",
        "Open-source machine learning tools",
        "Type safety in modern Python",
        "Cloud cost optimisation playbook",
        "Edge computing latency study",
        "Git branching workflows for teams",
        "REST API rate limiting strategies",
        "Automated testing with pytest",
        "Neural network quantisation guide",
        "Microservices observability metrics",
        "WebAssembly browser performance",
        "Debugging memory leaks in backend apps",
        "RAG pipeline evaluation metrics",
        "CI/CD pipeline speedups",
        "Serverless cold start benchmarks",
        "Compiler optimisation basics",
        "GraphQL vs REST trade-offs",
        "AI agent tool-calling patterns",
        "Developer productivity CLI setup",
    ],
    "gaming": [
        "Valorant pro tips and crosshairs",
        "Esports championship grand finals",
        "Best open-world RPG quests",
        "FPS aim training routine",
        "PC gaming GPU value comparison",
        "Indie roguelike hidden gems",
        "League tournament meta tier list",
        "Co-op survival games with friends",
        "Speedrun world record breakdown",
        "Competitive Valorant map control",
        "Mechanical keyboard switch guide",
        "Story-driven RPG soundtrack review",
        "Low-latency monitor settings",
        "Twitch streaming audio setup",
        "Battle royale late-game positioning",
        "Retro console emulation guide",
        "Fighting game frame data basics",
        "Valorant Masters clutch plays",
        "Custom PC airflow and cooling",
        "Multiplayer netcode explained",
        "Strategy game economy opening",
        "VR headset comfort mods",
        "Soulslike boss pattern guide",
        "Esports team roster shuffle",
        "Steam Deck battery tweaks",
        "Tactical shooter utility lineups",
        "RPG character build optimisation",
        "Sim racing wheel force feedback",
        "Game engine shader tricks",
        "Weekend ranked grind tips",
    ],
    "food": [
        "Authentic Karachi biryani recipe",
        "Street food tour in Lahore",
        "Single-origin pour over coffee",
        "Crispy sourdough bread starter",
        "15-minute weeknight pasta ideas",
        "Charcoal grilled tikka marinade",
        "Homemade ramen broth secrets",
        "Matcha dessert cafe favourites",
        "Spiced chai brewing ratio",
        "Cast iron skillet steak sear",
        "Fresh mango lassi summer drink",
        "Crispy air-fryer snacks",
        "Traditional halwa puri breakfast",
        "Vegan chickpea curry bowl",
        "Wood-fired Neapolitan pizza dough",
        "Quick protein-packed meal prep",
        "Knife skills for faster chopping",
        "Caramelised onion burger sauce",
        "Middle Eastern mezze platter",
        "Dark chocolate ganache tart",
        "Spicy Sichuan noodle stir fry",
        "Fermented hot sauce at home",
        "Weekend brunch pancake stack",
        "Healthy lunchbox rice bowls",
        "Peshawari chapli kabab spices",
        "Iced espresso tonic recipe",
        "Crispy samosa pastry folding",
        "Slow-cooked beef nihari guide",
        "Seasonal farmers market haul",
        "Budget student kitchen staples",
    ],
    "travel": [
        "Hunza Valley autumn road trip",
        "Solo backpacking budget guide",
        "Skardu hidden lakes itinerary",
        "Cheap flight booking alerts",
        "Tropical island beach hopping",
        "Northern mountains camping gear",
        "Train travel across Europe",
        "Swat Valley weekend getaway",
        "Carry-on packing checklist",
        "Sunrise hike above the clouds",
        "Historic old city walking tour",
        "Digital nomad cafe cities",
        "Fairy Meadows trek preparation",
        "Street photography travel tips",
        "Coastal highway scenic stops",
        "Visa-free destinations this year",
        "Mountain pass driving safety",
        "Boutique hostels vs hotels",
        "Food markets around the world",
        "Off-season tourism savings",
        "Desert stargazing camp guide",
        "Public transit passes explained",
        "Weekend city break planner",
        "Eco-friendly adventure lodges",
        "National park wildlife trails",
        "Travel insurance essentials",
        "Island ferry island-hopping route",
        "Language phrases for travellers",
        "Lightroom mobile travel presets",
        "Rainy day museum itineraries",
    ],
    "fitness": [
        "5km running pace improvement plan",
        "Full-body strength workout routine",
        "High-protein breakfast nutrition",
        "Morning mobility and stretching",
        "Progressive overload gym log",
        "HIIT cardio fat loss circuit",
        "Post-workout recovery and sleep",
        "Calisthenics pull-up progression",
        "Daily step count vs running",
        "Home dumbbell upper body split",
        "Hydration and electrolyte balance",
        "Marathon training week 4 recap",
        "Core stability planks and carries",
        "Macro tracking for beginners",
        "Squat depth and knee alignment",
        "Kettlebell swing form check",
        "Active rest day yoga flow",
        "Pre-workout caffeine timing",
        "Bench press shoulder safety",
        "Resistance band travel workout",
        "Zone 2 cardio heart rate guide",
        "Deadlift grip and bracing cues",
        "Plant-based protein sources",
        "Desk posture fix exercises",
        "Jump rope conditioning intervals",
        "Muscle hypertrophy rep ranges",
        "Warm-up drills before lifting",
        "Tracking body composition trends",
        "Evening walk metabolic benefits",
        "Beginner 3-day gym programme",
    ],
    "music": [
        "Late night lo-fi study beats",
        "Acoustic guitar fingerpicking riff",
        "Indie rock album of the year",
        "Live stadium concert highlights",
        "Hip-hop beat production breakdown",
        "Classic vinyl record collection",
        "Bedroom studio mic placement",
        "Coke Studio live session review",
        "Jazz chord progressions guide",
        "Workout hype playlist update",
        "Synthesizer bassline sound design",
        "Road trip sing-along tracks",
        "Songwriting melody hooks",
        "Classical piano relaxing pieces",
        "Electronic festival stage visuals",
        "Vocal warm-up exercises",
        "Bass guitar slap groove",
        "Drum machine rhythm patterns",
        "Rising South Asian indie artists",
        "Audio mixing EQ fundamentals",
        "Unplugged coffeehouse session",
        "Film score orchestral themes",
        "Lo-fi chillhop tape saturation",
        "Guitar pedalboard signal chain",
        "Music theory circle of fifths",
        "Live looping performance setup",
        "Best headphones for critical listening",
        "Sampling soul records legally",
        "Summer music festival lineup",
        "Midnight ambient synth drift",
    ],
    "finance": [
        "Index fund investing for beginners",
        "Monthly student budgeting template",
        "Emergency fund target calculation",
        "Tech stock earnings breakdown",
        "Compound interest long-term math",
        "Fintech digital wallet comparison",
        "Crypto market volatility risks",
        "Dividend portfolio cash flow",
        "Inflation hedge asset overview",
        "Tax-saving investment accounts",
        "Understanding P/E valuation ratios",
        "Freelancer invoicing and savings",
        "Automating salary transfers",
        "Bond yields and interest rates",
        "Avoiding lifestyle inflation traps",
        "Side hustle cash flow tracking",
        "Credit score factors explained",
        "Global markets weekly summary",
        "Real estate vs equity returns",
        "Dollar-cost averaging strategy",
        "Startup equity options basics",
        "Reading a company balance sheet",
        "High-yield savings accounts",
        "Retirement fund early start",
        "Currency exchange fee tips",
        "Portfolio rebalancing once a year",
        "Expense ratio impact on returns",
        "Payment gateway trends in fintech",
        "Small business cash reserve",
        "Financial literacy book notes",
    ],
}


def generate_dataset(seed: int = 42) -> tuple[list[dict], dict[str, dict]]:
    """Generate a deterministic seeded dataset of 240 posts and 6 seed users."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    posts: list[dict] = []
    post_num = 1
    for topic in TOPICS:
        sub_tags = TOPIC_TAGS[topic]
        titles = TOPIC_TITLES[topic]
        for idx in range(30):
            pid = f"p{post_num}"
            # Ensure the first two sub-tags appear frequently so declared user tags align naturally.
            if idx % 3 == 0:
                chosen_subs = [sub_tags[0], sub_tags[1]]
            elif idx % 3 == 1:
                chosen_subs = [sub_tags[0], sub_tags[2 + (idx % (len(sub_tags) - 2))]]
            else:
                chosen_subs = rng.sample(sub_tags, 2)

            tags = [topic] + chosen_subs
            title = f"{titles[idx]} #{post_num}"
            author = f"creator_{rng.randint(1, 24)}"

            # Long-tail likes distribution (~5 to ~2500)
            raw_pareto = float(np_rng.pareto(1.6))
            likes = max(3, min(2500, int(round(12 + raw_pareto * 45))))

            # Timestamp within last 14 days before REFERENCE_NOW
            age_seconds = rng.randint(60, 14 * 24 * 3600)
            created_dt = REFERENCE_NOW - timedelta(seconds=age_seconds)
            created_at = created_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

            posts.append(
                {
                    "id": pid,
                    "title": title,
                    "tags": tags,
                    "author": author,
                    "likes": likes,
                    "created_at": created_at,
                }
            )
            post_num += 1

    # Engagement counters (separate RNG so post ids, likes and dates stay identical).
    eng_rng = random.Random(seed + 1000)
    for post in posts:
        post["shares"] = int(post["likes"] * eng_rng.uniform(0.04, 0.18))
        post["saves"] = int(post["likes"] * eng_rng.uniform(0.05, 0.25))
        post["views"] = int(post["likes"] * eng_rng.uniform(8.0, 20.0)) + eng_rng.randint(20, 120)

    seed_specs = [
        (
            "u1",
            "Cricket fan",
            {"cricket": 1.0, "sports": 0.6},
            {"cricket": 0.7, "gaming": 0.3},
        ),
        (
            "u2",
            "Tech student",
            {"tech": 1.0, "ai": 0.7, "coding": 0.6},
            {"tech": 0.8, "finance": 0.2},
        ),
        (
            "u3",
            "Foodie traveller",
            {"food": 1.0, "travel": 0.8},
            {"food": 0.6, "travel": 0.4},
        ),
        (
            "u4",
            "Gamer",
            {"gaming": 1.0, "esports": 0.7},
            {"gaming": 0.75, "tech": 0.25},
        ),
        (
            "u5",
            "Fitness and money",
            {"fitness": 1.0, "finance": 0.8},
            {"fitness": 0.65, "finance": 0.35},
        ),
        (
            "u6",
            "New user",
            {},
            {},
        ),
    ]

    users: dict[str, dict] = {}
    for uid, name, declared, true_interests in seed_specs:
        simulated_likes: list[str] = []
        if true_interests:
            for post in posts:
                main_topic = post["tags"][0]
                prob = 0.80 if main_topic in true_interests else 0.05
                if rng.random() < prob:
                    simulated_likes.append(post["id"])
            rng.shuffle(simulated_likes)

        split_idx = int(round(0.70 * len(simulated_likes)))
        train_likes = simulated_likes[:split_idx]
        test_likes = simulated_likes[split_idx:]

        users[uid] = {
            "id": uid,
            "name": name,
            "interests": dict(declared),
            "declared_interests": dict(declared),
            "true_interests": dict(true_interests),
            "simulated_likes": simulated_likes,
            "train_likes": train_likes,
            "test_likes": test_likes,
            "liked": set(),
            "skipped": set(),
            "seen": set(),
        }

    return posts, users


if __name__ == "__main__":
    posts, users = generate_dataset(seed=42)
    print(f"Generated {len(posts)} posts across {len(TOPICS)} topics and {len(users)} seed users.")
    topic_counts = {t: sum(1 for p in posts if p["tags"][0] == t) for t in TOPICS}
    print(f"Posts per topic: {topic_counts}")
    likes_vals = [p["likes"] for p in posts]
    print(f"Likes range: min={min(likes_vals)}, median={int(np.median(likes_vals))}, max={max(likes_vals)}")
    for uid, u in users.items():
        print(
            f"  {uid} ({u['name']}): declared={u['interests']}, "
            f"sim_likes={len(u['simulated_likes'])}, "
            f"train={len(u['train_likes'])}, test={len(u['test_likes'])}"
        )


# ---------- Random users (how judges actually arrive) ----------

# Ways a real person might describe a topic, used to make declared interests noisy.
_TOPIC_ALIASES: dict[str, list[str]] = {
    "cricket": ["cricket", "psl", "sports", "t20"],
    "tech": ["tech", "programming", "ai", "coding", "technology"],
    "gaming": ["gaming", "games", "esports", "gamer", "valorant"],
    "food": ["food", "cooking", "street food", "foodie", "biryani"],
    "travel": ["travel", "hiking", "mountains", "backpacking", "trip"],
    "fitness": ["fitness", "gym", "workout", "running", "health"],
    "music": ["music", "guitar", "hip hop", "concerts", "songs"],
    "finance": ["finance", "investing", "stocks", "crypto", "money"],
}


def generate_random_users(posts: list[dict], n: int = 40, seed: int = 7) -> list[dict]:
    """Random people with hidden tastes, noisy self-descriptions and simulated likes.

    About 1 in 4 declares nothing (cold start); others describe 1 to 2 of their real topics
    in their own words, sometimes with an extra topic they don't actually like.
    """
    rng = random.Random(seed)
    users: list[dict] = []
    for k in range(n):
        n_topics = rng.choice([1, 1, 2, 2, 3])
        chosen = rng.sample(TOPICS, n_topics)
        raw = [rng.uniform(0.5, 1.0) for _ in chosen]
        total = sum(raw)
        true_interests = {t: round(w / total, 3) for t, w in zip(chosen, raw)}

        declared: dict[str, float] = {}
        if rng.random() >= 0.25:
            for t in rng.sample(chosen, min(len(chosen), rng.choice([1, 2]))):
                declared[rng.choice(_TOPIC_ALIASES[t])] = round(rng.uniform(0.6, 1.0), 2)
            if rng.random() < 0.3:
                noise = rng.choice([t for t in TOPICS if t not in chosen])
                declared[rng.choice(_TOPIC_ALIASES[noise])] = 0.4

        likes: list[str] = []
        for post in posts:
            topic = post["tags"][0]
            prob = 0.15 + 0.6 * true_interests[topic] if topic in true_interests else 0.03
            if rng.random() < prob:
                likes.append(post["id"])
        rng.shuffle(likes)
        split = int(round(0.7 * len(likes)))
        users.append(
            {
                "id": f"judge_{k + 1:02d}",
                "declared": declared,
                "true_interests": true_interests,
                "train_likes": likes[:split],
                "test_likes": likes[split:],
            }
        )
    return users


# ---------- Random new posts (the live stream) ----------

_TITLE_TWISTS = ["update", "explained", "in 60 seconds", "hot take", "thread", "live reaction",
                 "beginner guide", "what nobody tells you", "rated", "today"]


def random_new_post(rng: random.Random, topic: str | None = None) -> dict:
    """A plausible new post on a random (or given) topic, without id or date."""
    topic = topic or rng.choice(TOPICS)
    title = f"{rng.choice(TOPIC_TITLES[topic])}: {rng.choice(_TITLE_TWISTS)}"
    tags = [topic] + rng.sample(TOPIC_TAGS[topic], rng.choice([1, 2]))
    return {"title": title, "tags": tags, "author": f"creator_{rng.randint(1, 40)}"}
