"""Automated Seed Entity Resolver for Natural Language Queries.

Identifies topic entities and seed nodes directly from query text:
1. Extracts candidate mention phrases (n-grams, capitalized named entities).
2. Searches Neo4j (or local graph client) for matching entity names and aliases.
3. Cross-references candidates with retrieved top partition IDs to boost confidence.
4. Returns all relevant seed entities for multi-seed graph traversal.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, List, Optional, Sequence, Set

STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "cannot", "could", "couldn't",
    "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during",
    "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't",
    "have", "haven't", "having", "he", "her", "here", "hers", "herself", "him",
    "himself", "his", "how", "i", "if", "in", "into", "is", "isn't", "it", "its",
    "itself", "me", "more", "most", "mustn't", "my", "myself", "no", "nor", "not",
    "of", "off", "on", "once", "only", "or", "other", "ought", "our", "ours",
    "ourselves", "out", "over", "own", "same", "shan't", "she", "should", "shouldn't",
    "so", "some", "such", "than", "that", "the", "their", "theirs", "them",
    "themselves", "then", "there", "these", "they", "this", "those", "through",
    "to", "too", "under", "until", "up", "very", "was", "wasn't", "we", "were",
    "weren't", "what", "when", "where", "which", "while", "who", "whom", "why",
    "with", "won't", "would", "wouldn't", "you", "your", "yours", "yourself",
    "yourselves", "tell", "show", "find", "give", "name", "list", "present",
    "according", "work", "works", "write", "writes", "wrote", "written",
    "author", "authored", "city", "birthplace", "born"
}

# Query verbs and relation/type words describe what the user is asking about;
# they should not become entity mentions (e.g. "the founder" or "capital").
QUERY_TERMS = {
    "ability", "academic", "accepted", "access", "account", "acid", "action", "activating",
    "active", "actor", "addressee", "adjacent", "administration", "administrative", "admissible", "advisor",
    "affiliation", "afflicts", "afterword", "agnomen", "aid", "airline", "algorithm", "alignment",
    "allegiance", "alliance", "ambitus", "amended", "ammunition", "analog", "anatomical", "ancestral",
    "antagonist", "anthem", "antiparticle", "applied", "applies", "appointed", "approved", "approximation",
    "architect", "architectural", "archives", "area", "areas", "armament", "arms", "arrangement",
    "art", "arterial", "artist", "aspect", "assembly", "associated", "association", "assurance",
    "asteroid", "astronaut", "astronomical", "attributed", "atypi", "author", "authority", "avionics",
    "award", "backup", "bank", "banner", "base", "based", "basic", "basin",
    "basionym", "battle", "bbfc", "bearer", "best", "binding", "biological", "biology",
    "birth", "birthday", "birthplace", "board", "body", "book", "border", "bordering",
    "borders", "boundaries", "boundary", "bowling", "branch", "brand", "breed", "broadcast",
    "building", "burial", "bus", "business", "camera", "candidacy", "candidate", "canonization",
    "capability", "capital", "captain", "cardinality", "cargo", "carries", "carry", "case",
    "cast", "casualty", "catalog", "category", "cathedral", "catholic", "cause", "cell",
    "central", "cero", "certification", "chairperson", "character", "characters", "charge", "charted",
    "chess", "chief", "child", "children", "chivalric", "choreographer", "chromosome", "circumstances",
    "cites", "citizenship", "city", "claimed", "class", "classification", "climate", "closed",
    "club", "co", "coach", "coat", "code", "codomain", "coextensive", "cognomen",
    "coincident", "collection", "colonel", "color", "combative", "combination", "combines", "commander",
    "commemorates", "commissioned", "companion", "company", "compatible", "competed", "competition", "component",
    "composer", "compressor", "condition", "conductor", "conferred", "configuration", "conflict", "conjugate",
    "connecting", "connection", "connector", "connects", "consecrator", "conservation", "console", "constellation",
    "contains", "contested", "continent", "contractor", "contributed", "contributing", "contributor", "convicted",
    "coolant", "coordinate", "coordinates", "copyright", "corporate", "costume", "countries", "country",
    "county", "cover", "cpu", "created", "creative", "creator", "crew", "criterion",
    "crosses", "crossing", "crystal", "cuisine", "cultivar", "cultural", "culture", "curator",
    "currency", "cycle", "damaged", "dan", "data", "day", "days", "death",
    "debut", "decay", "decays", "decreased", "dedicated", "defendant", "defender", "degree",
    "deity", "deletion", "deme", "depends", "depicted", "depicts", "depositor", "depot",
    "deprecated", "deputy", "described", "describes", "description", "designated", "designation", "designed",
    "designer", "destination", "destinations", "destroyed", "destruction", "detention", "determination", "developer",
    "develops", "dialect", "diaspora", "different", "digital", "diocese", "diplomatic", "direct",
    "directed", "directing", "direction", "directionality", "director", "discipline", "discography", "discoverer",
    "discovery", "disjoint", "disputed", "distribution", "distributor", "district", "division", "dna",
    "docking", "doctoral", "domain", "donated", "downstream", "drafted", "drainage", "driver",
    "drug", "dual", "duplicated", "duplication", "ec", "eclipse", "ecological", "ecoregion",
    "edibility", "edition", "editor", "educated", "effect", "eight", "elected", "election",
    "elector", "electoral", "electrical", "electrification", "emergency", "employer", "emulates", "enclave",
    "enclosure", "encoded", "encodes", "end", "endemic", "energy", "engine", "engineer",
    "entity", "environmental", "enzyme", "episodes", "ethnic", "event", "examinations", "example",
    "excavation", "exchange", "exclave", "excluding", "executive", "exemplar", "exhibition", "explosivity",
    "expression", "eye", "fabrication", "facet", "fach", "facility", "factor", "family",
    "father", "feast", "feature", "fi", "fictional", "field", "figure", "file",
    "film", "filmed", "filming", "filmography", "filter", "final", "first", "flag",
    "flower", "followed", "follows", "font", "food", "foods", "foreword", "form",
    "format", "formation", "fossil", "found", "foundational", "founded", "founder", "fracturing",
    "framework", "fruit", "fuel", "function", "gait", "game", "gauge", "gender",
    "gene", "general", "genetic", "genre", "gentilicium", "geography", "geology", "given",
    "goal", "godparent", "government", "gpu", "graduate", "graduated", "gram", "grammatical",
    "group", "guest", "gui", "guidance", "habit", "habitat", "hair", "hand",
    "handedness", "haplogroup", "head", "headquarter", "headquarters", "health", "held", "heritage",
    "heuristic", "higher", "highest", "highway", "history", "holder", "holiday", "home",
    "homologous", "honor", "honorific", "host", "house", "hub", "hybrid", "hymenium",
    "iconographic", "identical", "ideology", "illustrator", "immediate", "impact", "implementation", "incarnation",
    "income", "index", "indicates", "indigenous", "industry", "inflorescence", "inflows", "influenced",
    "ingredient", "inheritance", "innervated", "innervates", "input", "insertion", "inspired", "instance",
    "institution", "instruction", "instrument", "instrumentation", "intangible", "intended", "interaction", "interacts",
    "interchange", "interested", "interleaves", "internet", "introduced", "inventor", "inversion", "investigated",
    "investor", "island", "issued", "issuer", "item", "iucn", "judge", "judicial",
    "jurisdiction", "kept", "killed", "kinship", "kyu", "label", "lake", "lakes",
    "landing", "language", "languages", "last", "launch", "laws", "leader", "league",
    "legal", "legislated", "legislative", "level", "library", "librettist", "license", "licensed",
    "lifestyle", "line", "linear", "linguistic", "lit", "lithography", "locality", "located",
    "location", "locomotion", "lower", "lowest", "lymphatic", "lyrics", "made", "magnetic",
    "main", "maintained", "major", "make", "makes", "management", "manager", "mandates",
    "manifestation", "manner", "manufactured", "manufacturer", "market", "marking", "mascot", "material",
    "matronym", "matter", "meal", "means", "measured", "measures", "mechanics", "medical",
    "melody", "member", "members", "metasubclass", "method", "metre", "metrically", "military",
    "minor", "mirrors", "mission", "mode", "molecular", "month", "monuments", "mood",
    "mother", "motto", "mount", "mountain", "mountains", "mouth", "mouthpiece", "movement",
    "movie", "mtdna", "muscle", "mushroom", "music", "musical", "named", "narrative",
    "narrator", "native", "natural", "negative", "network", "neurological", "neurotransmitter", "newspaper",
    "next", "noble", "nom", "nomen", "nomenclature", "nominated", "nominee", "normally",
    "notable", "notation", "note", "nov", "oath", "objective", "observatory", "occupant",
    "occupation", "occurrence", "offers", "office", "officeholder", "officer", "official", "officially",
    "open", "opened", "operated", "operating", "operator", "opposite", "option", "orbit",
    "order", "ordering", "organization", "organizer", "orientation", "origin", "original", "ortholog",
    "outflow", "overlaps", "overlies", "overrules", "owned", "owner", "package", "paradigm",
    "parent", "parliamentary", "part", "partially", "participant", "participants", "participating", "partner",
    "partnership", "parts", "party", "pathogen", "patient", "patron", "patronym", "payment",
    "peak", "penalty", "pendant", "people", "performance", "performer", "period", "periodic",
    "permanent", "person", "pet", "phase", "phone", "phoneme", "photography", "physical",
    "physically", "place", "plaintiff", "planet", "platform", "played", "playing", "plug",
    "point", "points", "pole", "political", "pollinated", "pollinator", "polytope", "port",
    "position", "positive", "possessed", "possible", "postsynaptic", "powered", "ppen", "practiced",
    "praenomen", "predictor", "prefix", "presenter", "president", "presynaptic", "primary", "print",
    "printed", "process", "produced", "producer", "product", "production", "professional", "professorship",
    "programmer", "programming", "progression", "project", "promoted", "property", "prosecutor", "protected",
    "protocol", "proved", "proxy", "public", "publication", "published", "publisher", "qualifies",
    "quality", "quantity", "race", "radio", "radix", "railway", "range", "rank",
    "rating", "ratio", "reached", "readable", "received", "record", "recorded", "recording",
    "recovered", "rector", "referee", "reference", "register", "registry", "regulated", "regulates",
    "regulatory", "relation", "relative", "release", "relegated", "religion", "religious", "removed",
    "repealed", "repeals", "replaced", "replacement", "replaces", "reply", "representative", "represented",
    "represents", "reserve", "reservoir", "residence", "review", "rider", "rights", "rite",
    "river", "role", "roman", "route", "rule", "said", "saint", "saros",
    "satellite", "scheduled", "scientific", "score", "scored", "screenwriter", "script", "seal",
    "season", "second", "secretary", "separated", "series", "served", "service", "set",
    "settlement", "setup", "sex", "sexual", "sexually", "shape", "share", "shared",
    "shares", "sibling", "side", "sidekick", "signal", "signalling", "signatory", "signed",
    "significant", "site", "sitter", "situated", "social", "socket", "software", "solid",
    "solution", "solved", "solves", "soundtrack", "source", "sourcing", "space", "spatial",
    "speaker", "speciality", "specialty", "species", "spectral", "spin", "spirit", "spoken",
    "sponsor", "spore", "sport", "sports", "spouse", "sprinter", "stage", "staining",
    "standards", "star", "start", "state", "stated", "statement", "states", "station",
    "statistical", "statistics", "status", "stepparent", "stock", "storyboard", "streak", "street",
    "structural", "structure", "student", "studied", "studies", "style", "subclass", "subject",
    "subsidiary", "substitute", "substitution", "substrate", "successful", "suffix", "supercharger", "superhuman",
    "superpartner", "supply", "supported", "supports", "surface", "symbol", "symptoms", "synonym",
    "system", "systems", "takeoff", "takes", "target", "taxon", "taxonomic", "teaching",
    "team", "teams", "tempo", "temporal", "tense", "term", "terminus", "terrain",
    "territorial", "territory", "terrorist", "text", "theme", "therapeutic", "thesis", "time",
    "title", "together", "tonality", "toolkit", "top", "topic", "topics", "torch",
    "totem", "tourist", "track", "tracklist", "traditionally", "train", "translation", "translator",
    "transmission", "transmitted", "transport", "transported", "treated", "treatment", "tributary", "tug",
    "tv", "twinned", "type", "typeface", "types", "typology", "undercarriage", "underlies",
    "unesco", "union", "unit", "universe", "unveiled", "update", "upstream", "use",
    "used", "uses", "vaccine", "valid", "valvetrain", "variable", "variant", "vehicle",
    "venous", "venue", "version", "vertex", "vessel", "via", "vice", "victory",
    "view", "voice", "volcanic", "volcano", "vox", "water", "watercourse", "wears",
    "website", "week", "wheel", "wi", "wikidata", "wing", "winner", "within",
    "work", "works", "world", "worshipped", "writable", "write", "writing", "written",
    "wrote", "wwf", "year", "young", "youth", "zone", "zoological",
}
MENTION_STOP_WORDS = STOP_WORDS | QUERY_TERMS


QUERY_PREFIXES = (
    "tell me everything about the ", "tell me everything about ",
    "tell me all about the ", "tell me all about ",
    "tell me more about the ", "tell me more about ",
    "tell me about the ", "tell me about ",
    "give me everything about the ", "give me everything about ",
    "give me all info about the ", "give me all info about ",
    "give me all information about the ", "give me all information about ",
    "give me info about the ", "give me info about ",
    "give me information about the ", "give me information about ",
    "what can you tell me about the ", "what can you tell me about ",
    "what do you know about the ", "what do you know about ",
    "can you tell me about the ", "can you tell me about ",
    "what is a ", "what is an ", "what is the ", "what is ",
    "what are the ", "what are ",
    "when is the ", "when is ", "when was the ", "when was ",
    "who is the ", "who is ", "who was the ", "who was ",
    "where is the ", "where is ",
)


@dataclass(frozen=True)
class ResolvedSeed:
    """A candidate seed entity identified from the query."""

    entity_id: str
    entity_name: str
    description: str
    confidence: float
    matched_term: str
    partition_id: Optional[int] = None


class EntitySeedResolver:
    """Resolves one or more seed entities from query text using Graph search and Partition context."""

    def __init__(self, db_client: Any) -> None:
        self.db_client = db_client

    def extract_mentions(self, query: str) -> list[str]:
        """Extract likely subject names, preserving natural entity phrases and prepositions."""
        q = query.strip()
        q_lower = q.lower()
        for prefix in QUERY_PREFIXES:
            if q_lower.startswith(prefix):
                q = q[len(prefix):].strip()
                break

        q_clean = re.sub(r"[\?\.!]+$", "", q).strip()
        q_norm = q_clean.replace("’", "'")
        raw_tokens = [t for t in re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?", q_norm) if t]
        if not raw_tokens:
            return []

        candidates: list[str] = []

        # 1. Full subject phrase (e.g. "independence day of india", "india's independence day")
        if len(raw_tokens) > 1:
            candidates.append(q_norm)
            candidates.append(q_norm.title())
            if "'s" in q_norm:
                candidates.append(q_norm.replace("'s", "s"))
                candidates.append(q_norm.replace("'s", ""))

        # 2. Sliding n-grams from length 5 down to 1 over raw tokens (preserving prepositions like 'of' in phrases)
        for gram_size in range(min(5, len(raw_tokens)), 0, -1):
            for i in range(len(raw_tokens) - gram_size + 1):
                gram_tokens = raw_tokens[i : i + gram_size]
                # Ignore phrases composed entirely of stop words or conversational query words
                if not any(t.lower() not in MENTION_STOP_WORDS for t in gram_tokens):
                    continue
                phrase = " ".join(gram_tokens).strip()
                candidates.append(phrase)
                candidates.append(phrase.title())
                if "'s" in phrase:
                    no_apos = phrase.replace("'s", "").strip()
                    candidates.append(no_apos)
                    candidates.append(no_apos.title())

        # 3. Stop-word stripped n-grams for robust coverage of complex sentences
        significant = [w for w in raw_tokens if w.lower() not in MENTION_STOP_WORDS and len(w) >= 2]
        for gram_size in range(min(4, len(significant)), 0, -1):
            for i in range(len(significant) - gram_size + 1):
                phrase = " ".join(significant[i : i + gram_size]).strip()
                candidates.append(phrase)
                candidates.append(phrase.title())

        seen: set[str] = set()
        unique_candidates: list[str] = []
        filter_words = {"the", "is", "of", "a", "an", "in", "to", "for", "are", "was", "were", "and"}
        for candidate in candidates:
            c_clean = candidate.strip()
            if c_clean.lower() not in filter_words and len(c_clean) >= 2 and c_clean not in seen:
                seen.add(c_clean)
                unique_candidates.append(c_clean)
        return unique_candidates

    def resolve(
        self,
        query: str,
        partition_hits: Sequence[dict] = (),
        max_seeds: int = 3,
        min_confidence: float = 0.35,
    ) -> list[ResolvedSeed]:
        """Resolve relevant seed entities from the query, prioritizing matching partition members.
        
        Args:
            query: The user query string.
            partition_hits: Hits returned from SubgraphRetriever.
            max_seeds: Maximum number of distinct seed entities to return.
            min_confidence: Threshold confidence score for accepting a seed.
        """
        candidates = self.extract_mentions(query)
        if not candidates:
            return []

        # Gather partition scope for boosting
        allowed_partition_ids: Set[int] = set()
        allowed_entity_ids: Set[str] = set()
        for hit in partition_hits:
            pid = hit.get("partition_id", hit.get("community_id"))
            if pid is not None:
                allowed_partition_ids.add(int(pid))
            for eid in hit.get("entity_ids", []):
                allowed_entity_ids.add(eid)

        # Query Neo4j / DB Client for candidate entities
        cypher_candidates = list(dict.fromkeys(candidates + [c.title() for c in candidates]))
        cypher = """
        MATCH (e:Entity)
        WHERE e.Entity_Name IN $candidates
        RETURN e.Entity_ID AS id,
                        e.Entity_Name AS name,
                        e.Entity_Description AS description,
                        e.partition_id AS partition_id,
                        e.Entity_Name AS matched_term,
                        e.Entity_Aliases AS aliases
        LIMIT 40
        """
        try:
            records = self.db_client.run_query(cypher, {"candidates": cypher_candidates[:80]})
        except Exception:
            records = []

        # Always supplement exact-name hits with aliases. A generic exact hit
        # (such as "the founder") must not suppress a relevant alias hit (Apple).
        alias_terms = list(dict.fromkeys(term.casefold() for term in candidates))
        alias_query = " OR ".join(
            '"' + term.replace("\\", "\\\\").replace('"', '\\"') + '"'
            for term in alias_terms[:40]
        )
        try:
            alias_records = self.db_client.run_query(
                "CALL db.index.fulltext.queryNodes('entity_alias_lookup', $query, {limit: 3000}) "
                "YIELD node, score "
                "RETURN node.Entity_ID AS id, node.Entity_Name AS name, "
                "node.Entity_Description AS description, node.partition_id AS partition_id, "
                "node.Entity_Aliases AS aliases, score",
                {"query": alias_query},
            )
            records.extend(alias_records)
        except Exception:
            pass

        # Score and rank candidates
        scored_seeds: dict[str, ResolvedSeed] = {}
        for rec in records:
            eid = str(rec.get("id", ""))
            name = str(rec.get("name") or eid)
            desc = str(rec.get("description") or "")
            pid = rec.get("partition_id")
            aliases = {str(alias).casefold() for alias in (rec.get("aliases") or [])}
            term = str(rec.get("matched_term") or "")
            if term.lower() == name.lower():
                term = next(
                    (candidate for candidate in candidates if candidate.casefold() == name.casefold()),
                    name,
                )
            else:
                term = next(
                    (candidate for candidate in candidates if candidate.casefold() == name.casefold() or candidate.casefold() in aliases),
                    "",
                )
            if not term:
                continue

            if not eid:
                continue

            term_lower = term.lower()
            name_lower = name.lower()

            # Base score from matching quality
            if term_lower == name_lower or term_lower in aliases:
                base_score = 1.0
            elif term_lower in name_lower:
                base_score = 0.5 + 0.4 * (len(term) / max(len(name), 1))
            else:
                base_score = 0.4

            # Length bonus for specific multi-word mentions
            length_bonus = min(0.3, len(term_lower.split()) * 0.1)

            # High-confidence partition alignment boost
            partition_boost = 0.0
            if pid is not None and int(pid) in allowed_partition_ids:
                partition_boost = 0.5
            elif eid in allowed_entity_ids:
                partition_boost = 0.5

            # Description substance boost: comprehensive entities get prioritized over stubs
            desc_bonus = min(0.15, len(desc.split()) / 500.0) if desc else 0.0

            # Penalize entertainment homonyms (albums, songs, singles) for general concept queries
            media_penalty = 0.0
            query_lower = query.lower()
            if any(query_lower.startswith(p) for p in ("what is a ", "what is an ", "what is ")) and not any(m in query_lower for m in ("album", "song", "film", "movie", "band")):
                desc_sample = desc[:140].lower()
                if any(m in desc_sample for m in ("studio album", "compilation album", "single by", "song by", "film directed")):
                    media_penalty = 0.25

            total_confidence = base_score + length_bonus + partition_boost + desc_bonus - media_penalty

            if total_confidence < min_confidence:
                continue

            # Keep highest scoring instance for each entity
            if eid not in scored_seeds or total_confidence > scored_seeds[eid].confidence:
                scored_seeds[eid] = ResolvedSeed(
                    entity_id=eid,
                    # Show the user-facing mention when the KG's canonical label
                    # is a poor alias (e.g. Q2766 is labelled "Jesus phone").
                    entity_name=name if term_lower == name_lower else term.title(),
                    description=desc,
                    confidence=total_confidence,
                    matched_term=term,
                    partition_id=int(pid) if pid is not None else None,
                )

        ranked = sorted(scored_seeds.values(), key=lambda s: s.confidence, reverse=True)
        # Non-Maximum Span Suppression (NMS): Discard sub-token fragments if a longer phrase was matched
        query_lower = query.lower()
        accepted_spans: list[str] = []
        filtered_ranked: list[ResolvedSeed] = []
        for seed in ranked:
            m = seed.matched_term.lower()
            occ = query_lower.count(m)
            claimed = sum(span.count(m) for span in accepted_spans)
            if occ <= claimed:
                continue
            filtered_ranked.append(seed)
            accepted_spans.append(m)

        # For general queries with a single mention, allow up to 2 homonyms so graph traversal explores both.
        unique_candidate_phrases = {c.casefold() for c in candidates}
        max_per_mention = 2 if len(unique_candidate_phrases) <= 1 else 1
        selected: list[ResolvedSeed] = []
        mention_counts: dict[str, int] = {}
        for seed in filtered_ranked:
            mention_key = seed.matched_term.casefold()
            if mention_counts.get(mention_key, 0) >= max_per_mention:
                continue
            selected.append(seed)
            mention_counts[mention_key] = mention_counts.get(mention_key, 0) + 1
            if len(selected) >= max_seeds:
                break
        return selected
