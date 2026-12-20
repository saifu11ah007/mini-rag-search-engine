"""Built-in synthetic multi-topic document corpus and graded QA queries."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import random


@dataclass(frozen=True)
class Document:
    """A single document in the synthetic retrieval corpus."""

    doc_id: str
    title: str
    topic: str
    text: str


@dataclass(frozen=True)
class Query:
    """An evaluation query with graded document relevance judgments."""

    query_id: str
    text: str
    topic: str
    relevance: dict[str, int]


TOPICS: tuple[str, ...] = (
    "astronomy",
    "distributed_systems",
    "nutrition",
    "renewable_energy",
    "botany",
)

_DOCUMENTS: tuple[Document, ...] = (
    Document(
        doc_id="astro_01",
        title="Transit Photometry and Exoplanet Discovery",
        topic="astronomy",
        text=(
            "Transit photometry detects exoplanets by measuring the small, periodic dip in "
            "brightness as an orbiting world crosses in front of its host star. The light curve "
            "reveals both the orbital period and the planet radius relative to the stellar disk. "
            "Astronomers pair transit detections with radial velocity measurements to determine "
            "mass and bulk density, distinguishing rocky worlds from puffy gas giants."
        ),
    ),
    Document(
        doc_id="astro_02",
        title="Space Telescopes and Infrared Observation",
        topic="astronomy",
        text=(
            "Space telescopes operate above Earth's atmosphere to avoid distortion and capture "
            "infrared wavelengths blocked by water vapor. Cryogenic cooling and multi-layer "
            "thermal shields keep detectors cold near a Lagrange point so instrument heat does "
            "not drown out faint cosmic signals. Infrared spectroscopy pierces dense dust clouds "
            "to examine star-forming nebulae and highly redshifted early galaxies."
        ),
    ),
    Document(
        doc_id="astro_03",
        title="Stellar Evolution and Supernova Remnants",
        topic="astronomy",
        text=(
            "Stars spend most of their lives on the main sequence fusing hydrogen fuel into "
            "helium inside their cores. When hydrogen is depleted, a sun-like star expands into "
            "a red giant and eventually sheds a planetary nebula around a cooling white dwarf. "
            "Massive stars instead fuse heavier elements until iron core collapse triggers a "
            "supernova shockwave, leaving behind a neutron star or black hole."
        ),
    ),
    Document(
        doc_id="dist_01",
        title="Consensus Protocols and Leader Election",
        topic="distributed_systems",
        text=(
            "Distributed consensus protocols such as Raft keep replicated state machines "
            "consistent across faulty cluster nodes. A single elected leader appends client "
            "commands to a replicated log and sends periodic heartbeat messages to maintain "
            "authority across numbered terms. Requiring a quorum majority for leader election "
            "and log commits prevents split-brain failures during network partitions."
        ),
    ),
    Document(
        doc_id="dist_02",
        title="Caching Strategies and Eviction Policies",
        topic="distributed_systems",
        text=(
            "Read-heavy services lower response latency and protect databases by keeping hot "
            "keys in memory caches using cache-aside or write-through patterns. Bounded memory "
            "budgets rely on eviction policies such as least recently used and time-to-live "
            "expiration to keep hit ratios high. Careful cache invalidation and request "
            "coalescing prevent stale reads and thundering herd spikes after key expiry."
        ),
    ),
    Document(
        doc_id="dist_03",
        title="Observability with Traces and Metrics",
        topic="distributed_systems",
        text=(
            "Modern microservice architectures rely on structured logs, numeric metrics, and "
            "distributed tracing to monitor service availability. Propagating a correlation "
            "identifier across RPC boundaries links individual spans into an end-to-end call "
            "graph. Engineers track percentile tail latency, error budgets, and alert thresholds "
            "to diagnose upstream bottlenecks quickly during production incidents."
        ),
    ),
    Document(
        doc_id="nutr_01",
        title="Dietary Fiber and Gut Microbiome Health",
        topic="nutrition",
        text=(
            "Dietary fiber passes through the small intestine undigested, feeding beneficial "
            "bacteria inside the colon. Gut microbes ferment soluble fiber from oats, legumes, "
            "and apples into short-chain fatty acids that nourish the colon lining and dampen "
            "inflammation. Soluble gels also slow carbohydrate absorption, supporting a steadier "
            "glycemic response alongside the bulk-forming benefits of insoluble whole grains."
        ),
    ),
    Document(
        doc_id="nutr_02",
        title="Electrolytes and Athletic Hydration",
        topic="nutrition",
        text=(
            "Prolonged endurance exercise increases sweat rate and depletes both water and "
            "essential electrolytes, especially sodium, potassium, and magnesium. Replacing "
            "sodium alongside fluids maintains blood plasma volume and osmotic pressure, "
            "improving fluid retention compared with plain water alone. Balanced oral "
            "rehydration supports nerve signaling and lowers the risk of muscle cramping."
        ),
    ),
    Document(
        doc_id="nutr_03",
        title="Dietary Fats and Micronutrient Absorption",
        topic="nutrition",
        text=(
            "Healthy dietary lipids from olive oil, avocados, and walnuts provide essential "
            "omega-three fatty acids that preserve cell membrane integrity and regulate "
            "inflammatory pathways. During digestion, bile salts emulsify fats into micelles "
            "that enable absorption of fat-soluble vitamins across the intestinal wall. Meals "
            "lacking dietary fat therefore reduce uptake of vitamins A, D, E, and K."
        ),
    ),
    Document(
        doc_id="energy_01",
        title="Perovskite Solar Cells and Efficiency",
        topic="renewable_energy",
        text=(
            "Perovskite solar cells attract strong interest because their tunable band gap and "
            "low-cost solution fabrication complement conventional silicon wafers. Stacking a "
            "wide-gap perovskite layer over silicon creates a tandem junction that harvests "
            "both blue and red photons for higher conversion efficiency. Encapsulation barriers "
            "are essential to shield rooftop panels from moisture and thermal degradation."
        ),
    ),
    Document(
        doc_id="energy_02",
        title="Offshore Wind Turbines and Wake Effects",
        topic="renewable_energy",
        text=(
            "Offshore wind farms capture stronger, steadier marine breezes with taller hub "
            "heights and long composite rotor blades to achieve a high capacity factor. "
            "Downstream turbines sitting inside an upstream turbine wake experience reduced wind "
            "speed and extra turbulence, increasing aerodynamic drag and structural fatigue. "
            "Optimal spacing layouts, monopile foundations, and subsea cables maximize output."
        ),
    ),
    Document(
        doc_id="energy_03",
        title="Grid-Scale Battery Storage and Frequency Control",
        topic="renewable_energy",
        text=(
            "Utility-scale lithium iron phosphate batteries smooth renewable intermittency from "
            "variable solar panels and wind farms. Fast inverter response lets grid-scale "
            "storage deliver sub-second frequency regulation, peak shaving, and spinning "
            "reserve services. Integrated thermal management preserves cycle life while "
            "enabling energy arbitrage between midday surplus and evening demand peaks."
        ),
    ),
    Document(
        doc_id="bot_01",
        title="Photosynthesis and Light-Harvesting Pigments",
        topic="botany",
        text=(
            "Within leaf mesophyll cells, chlorophyll pigments embedded in chloroplast thylakoid "
            "membranes absorb solar photon energy to drive the light reactions. These reactions "
            "split water, release oxygen, and generate ATP and NADPH that power carbon fixation "
            "inside the Calvin cycle. Stomatal conductance balances carbon dioxide intake "
            "against water loss during steady glucose synthesis."
        ),
    ),
    Document(
        doc_id="bot_02",
        title="Mycorrhizal Networks and Root Symbiosis",
        topic="botany",
        text=(
            "Most terrestrial plants form a symbiotic partnership with mycorrhizal fungi whose "
            "fine soil hyphae extend far beyond the root system. The fungal network increases "
            "phosphorus uptake and nitrogen exchange from poor soils while boosting drought "
            "resilience. In return, host plants allocate sugars from photosynthesis to the fungi, "
            "supporting shared nutrient transport and seedling survival across forest floors."
        ),
    ),
    Document(
        doc_id="bot_03",
        title="Pollination Ecology and Floral Signals",
        topic="botany",
        text=(
            "Flowering plants rely on coevolution with animal pollinators to transfer pollen "
            "efficiently and promote cross-pollination genetic diversity. Petals display "
            "ultraviolet nectar guides and emit volatile floral scents timed to insect activity "
            "windows, rewarding visitors with nectar and pollen. Effective pollen deposition on "
            "a receptive stigma ensures fertilization and viable seed dispersal."
        ),
    ),
)

_QUERIES: tuple[Query, ...] = (
    Query("q_astro_01", "How does transit photometry detect exoplanets around a host star?", "astronomy", {"astro_01": 3, "astro_02": 1}),
    Query("q_astro_02", "Why are infrared space telescopes cooled to observe distant galaxies?", "astronomy", {"astro_02": 3, "astro_01": 1, "astro_03": 1}),
    Query("q_astro_03", "What happens after a massive star runs out of hydrogen fuel?", "astronomy", {"astro_03": 3, "astro_02": 1}),
    Query("q_dist_01", "How do quorum majorities prevent split-brain failures during leader election?", "distributed_systems", {"dist_01": 3, "dist_03": 1}),
    Query("q_dist_02", "Which eviction policy and invalidation strategies reduce latency for hot keys?", "distributed_systems", {"dist_02": 3, "dist_01": 1, "dist_03": 1}),
    Query("q_dist_03", "How can microservice teams diagnose tail latency bottlenecks across call graphs?", "distributed_systems", {"dist_03": 3, "dist_02": 2}),
    Query("q_nutr_01", "How does soluble fiber support beneficial gut bacteria and glycemic control?", "nutrition", {"nutr_01": 3, "nutr_03": 1}),
    Query("q_nutr_02", "Why do endurance athletes replace sodium and potassium during heavy sweating?", "nutrition", {"nutr_02": 3, "nutr_01": 1}),
    Query("q_nutr_03", "How do dietary lipids aid uptake of vitamins A, D, E, and K?", "nutrition", {"nutr_03": 3, "nutr_01": 1}),
    Query("q_energy_01", "What makes tandem perovskite and silicon solar panels reach higher efficiency?", "renewable_energy", {"energy_01": 3, "energy_03": 1}),
    Query("q_energy_02", "How do turbine wakes and blade spacing affect offshore wind capacity factor?", "renewable_energy", {"energy_02": 3, "energy_03": 1}),
    Query("q_energy_03", "How do utility batteries balance grid frequency and smooth intermittent output?", "renewable_energy", {"energy_03": 3, "energy_01": 2, "energy_02": 2}),
    Query("q_bot_01", "Where do chloroplasts convert photon energy into sugars through carbon fixation?", "botany", {"bot_01": 3, "bot_02": 1}),
    Query("q_bot_02", "How do fungal hyphae exchange soil phosphorus for plant carbon?", "botany", {"bot_02": 3, "bot_01": 1}),
    Query("q_bot_03", "How do flowers attract pollinators to improve cross-pollination and seed diversity?", "botany", {"bot_03": 3, "bot_02": 1}),
)


def _select_topics(topics: Sequence[str] | None) -> tuple[str, ...]:
    """Validate and deduplicate requested topic names."""
    if topics is None:
        return TOPICS
    if len(topics) == 0:
        raise ValueError("topics must not be empty")
    unknown = sorted({topic for topic in topics if topic not in TOPICS})
    if unknown:
        raise ValueError(f"Unknown topic(s): {', '.join(unknown)}")
    return tuple(dict.fromkeys(topics))


def validate_relevance(documents: Sequence[Document], queries: Sequence[Query]) -> None:
    """Validate ID uniqueness and graded relevance integrity across corpus and queries."""
    doc_ids = [doc.doc_id for doc in documents]
    if len(doc_ids) != len(set(doc_ids)):
        raise ValueError("Duplicate doc_id found in documents")
    doc_id_set = set(doc_ids)

    query_ids = [query.query_id for query in queries]
    if len(query_ids) != len(set(query_ids)):
        raise ValueError("Duplicate query_id found in queries")

    for query in queries:
        if not query.relevance:
            raise ValueError(f"Query {query.query_id!r} has empty relevance judgments")
        for doc_id, grade in query.relevance.items():
            if doc_id not in doc_id_set:
                raise ValueError(
                    f"Query {query.query_id!r} references missing document {doc_id!r}"
                )
            if isinstance(grade, bool) or not isinstance(grade, int) or grade <= 0:
                raise ValueError(
                    f"Query {query.query_id!r} has invalid relevance grade {grade!r} for {doc_id!r}"
                )


def build_corpus(
    topics: Sequence[str] | None = None,
    seed: int = 42,
    shuffle: bool = False,
) -> tuple[list[Document], list[Query]]:
    """Return filtered synthetic documents and queries with isolated relevance maps."""
    selected = set(_select_topics(topics))
    docs = [doc for doc in _DOCUMENTS if doc.topic in selected]
    doc_ids = {doc.doc_id for doc in docs}
    queries = [
        Query(
            query_id=query.query_id,
            text=query.text,
            topic=query.topic,
            relevance={d: g for d, g in query.relevance.items() if d in doc_ids},
        )
        for query in _QUERIES
        if query.topic in selected
    ]
    validate_relevance(docs, queries)

    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(docs)
        rng.shuffle(queries)
    return docs, queries


def get_documents(
    topics: Sequence[str] | None = None,
    seed: int = 42,
    shuffle: bool = False,
) -> list[Document]:
    """Return only the documents from the built-in synthetic corpus."""
    docs, _ = build_corpus(topics=topics, seed=seed, shuffle=shuffle)
    return docs


def get_queries(
    topics: Sequence[str] | None = None,
    seed: int = 42,
    shuffle: bool = False,
) -> list[Query]:
    """Return only the labeled QA queries from the built-in synthetic corpus."""
    _, queries = build_corpus(topics=topics, seed=seed, shuffle=shuffle)
    return queries
