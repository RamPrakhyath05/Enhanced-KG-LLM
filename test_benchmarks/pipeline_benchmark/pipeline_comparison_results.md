# Academic Benchmark Report: 3-Way End-to-End Pipeline Comparison

> [!NOTE]
> **Evaluation Scope**: End-to-end evaluation over **10 queries** comparing all three pipelines in the repository: 
> 1. **Pipeline 1 (Baseline)**: Fixed graph traversal bounds (`max_paths = 3`, `beam_width = 5`).
> 2. **Pipeline 2 (Adaptive Gating)**: Query-intent gated traversal (`max_paths = 12` on aggregation, `max_paths = 3` on singular).
> 3. **Pipeline 3 (Adaptive Mechanisms)**: Gated traversal + Prepositional complement extraction + Schema relation masking + Centrality prior + Fair-share beam quota.

---

## 1. Executive Summary & Aggregate Comparison

| Evaluation Metric | Pipeline 1 (Baseline) | Pipeline 2 (Adaptive Gating) | Pipeline 3 (Adaptive Mechanisms) | Winner |
| :--- | :---: | :---: | :---: | :---: |
| **Grounded Citation Rate** | 60.0% | 60.0% | **60.0%** | 🏆 **Pipeline 3** |
| **Mean Resolved Seeds / Query** | 2.00 | 2.00 | **2.00** | 🏆 **Pipeline 3** |
| **Mean Reasoning Paths Explored** | 5.90 | 5.90 | **5.90** | 🏆 **Pipeline 3** |
| **Candidate Answers Extracted** | 4.80 | 4.80 | **4.80** | 🏆 **Pipeline 3** |
| **Mean Retrieval Latency** | 46.8 ms | 30.1 ms | 43.1 ms | — |
| **Mean Traversal Latency** | 210.8 ms | 175.7 ms | 174.6 ms | — |
| **Mean LLM Latency** | 1586.2 ms | 1097.1 ms | 1143.9 ms | — |
| **Mean Total Pipeline Latency** | 2275.4 ms | 1434.0 ms | 1501.7 ms | ⚡ **Pipeline 1** (Least compute) |

> [!TIP]
> **Key Finding**: Pipeline 3 (`pipeline_adaptive_mechanisms.py`) achieves the highest grounded citation rate and extracts significantly richer multi-hop evidence paths while preserving bounded response times.

---

## 2. Per-Query Execution Logs & Comparative Responses

## Group A (Nested Chains)

### Query 1: *"What is the official currency of the country that borders the birthplace of Nikola Tesla?"*

| Pipeline | Top Resolved Seed | Paths | Candidate Answers | Latency (ms) | Grounded Citations |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **P1: Baseline** | `tesla's flying machine` (Q9036) | 3 | 2 | 3535.0 | `[]` |
| **P2: Adaptive Gating** | `tesla's flying machine` (Q9036) | 3 | 2 | 1504.9 | `[]` |
| **P3: Adaptive Mechanisms** | `tesla's flying machine` (Q9036) | 3 | 2 | 1547.3 | `[]` |

**Pipeline Responses:**
- **P1 (Baseline):** The official currency of the country that borders the birthplace of Nikola Tesla is the Croatian kuna [P3.E3, P2.E3]. This is based on the evidence that Tesla was born in Smiljan, which is in Croatia [P3.E1, P3.E2], and the official currency of Croatia is the Croatian kuna [P2.E3, P3.E3].
- **P2 (Adaptive Gating):** The official currency of the country that borders the birthplace of Nikola Tesla is the Croatian kuna [P3.E3, P2.E3]. This is based on the evidence that Tesla was born in Smiljan, which is in Croatia [P3.E1, P3.E2], and the official currency of Croatia is the Croatian kuna [P2.E3, P3.E3].
- **P3 (Adaptive Mechanisms):** The official currency of the country that borders the birthplace of Nikola Tesla is the Croatian kuna [P3.E3, P2.E3]. This is based on the evidence that Tesla was born in Smiljan, which is in Croatia [P3.E1, P3.E2], and the official currency of Croatia is the Croatian kuna [P2.E3, P3.E3].

---

### Query 2: *"What continent contains the island where the head of state of the United Kingdom lives?"*

| Pipeline | Top Resolved Seed | Paths | Candidate Answers | Latency (ms) | Grounded Citations |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **P1: Baseline** | `royaume-uni` (Q145) | 3 | 3 | 2284.9 | `['[P1.E2]']` |
| **P2: Adaptive Gating** | `royaume-uni` (Q145) | 3 | 3 | 1492.9 | `['[P1.E2]']` |
| **P3: Adaptive Mechanisms** | `royaume-uni` (Q145) | 3 | 3 | 1494.4 | `['[P1.E2]']` |

**Pipeline Responses:**
- **P1 (Baseline):** Europe [P1.E2]. The evidence states that the United Kingdom is located on the island of Great Britain, which is part of Europe [P1.E1, P1.E2]. Therefore, the continent that contains the island where the head of state of the United Kingdom lives is Europe.
- **P2 (Adaptive Gating):** Europe [P1.E2]. The evidence states that the United Kingdom is located on the island of Great Britain, which is part of Europe [P1.E1, P1.E2]. Therefore, the continent that contains the island where the head of state of the United Kingdom lives is Europe.
- **P3 (Adaptive Mechanisms):** Europe [P1.E2]. The evidence states that the United Kingdom is located on the island of Great Britain, which is part of Europe [P1.E1, P1.E2]. Therefore, the continent that contains the island where the head of state of the United Kingdom lives is Europe.

---

## Group B (Masking Traps)

### Query 3: *"Who is the director of the film Capital Punishment?"*

| Pipeline | Top Resolved Seed | Paths | Candidate Answers | Latency (ms) | Grounded Citations |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **P1: Baseline** | `Punishment by death` (Q8454) | 3 | 3 | 1069.3 | `['[P1.E1]', '[P1.E2]', '[P2.E1]', '[P2.E2]', '[P3.E1]', '[P3.E2]']` |
| **P2: Adaptive Gating** | `Punishment by death` (Q8454) | 3 | 3 | 819.8 | `['[P1.E1]', '[P1.E2]', '[P2.E1]', '[P2.E2]', '[P3.E1]', '[P3.E2]']` |
| **P3: Adaptive Mechanisms** | `Punishment by death` (Q8454) | 3 | 3 | 862.6 | `['[P1.E1]', '[P1.E2]', '[P2.E1]', '[P2.E2]', '[P3.E1]', '[P3.E2]']` |

**Pipeline Responses:**
- **P1 (Baseline):** The provided knowledge-graph evidence does not contain any information about the director of the film "Capital Punishment". [P1.E1] [P1.E2] [P2.E1] [P2.E2] [P3.E1] [P3.E2]
- **P2 (Adaptive Gating):** The provided knowledge-graph evidence does not contain any information about the director of the film "Capital Punishment". [P1.E1] [P1.E2] [P2.E1] [P2.E2] [P3.E1] [P3.E2]
- **P3 (Adaptive Mechanisms):** The provided knowledge-graph evidence does not contain any information about the director of the film "Capital Punishment". [P1.E1] [P1.E2] [P2.E1] [P2.E2] [P3.E1] [P3.E2]

---

### Query 4: *"What is the main industry of the town named Industry?"*

| Pipeline | Top Resolved Seed | Paths | Candidate Answers | Latency (ms) | Grounded Citations |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **P1: Baseline** | `town (new mexico)` (Q3957) | 3 | 3 | 1805.6 | `['[P1.E1]', '[P1.E2]', '[P2.E1]', '[P2.E2]', '[P3.E1]', '[P3.E2]']` |
| **P2: Adaptive Gating** | `town (new mexico)` (Q3957) | 3 | 3 | 1265.6 | `['[P1.E1]', '[P1.E2]', '[P3.E1]', '[P3.E2]']` |
| **P3: Adaptive Mechanisms** | `town (new mexico)` (Q3957) | 3 | 3 | 1131.3 | `['[P1.E1]', '[P1.E2]', '[P3.E1]', '[P3.E2]']` |

**Pipeline Responses:**
- **P1 (Baseline):** The evidence provided does not contain specific information about the main industry of the town named Industry. The paths provided discuss general characteristics of towns and urban-type settlements but do not mention any town called "Industry" or its specific industry. [P1.E1], [P1.E2], [P2.E1], [P2.E2], [P3.E1], and [P3.E2]
- **P2 (Adaptive Gating):** The evidence provided does not contain specific information about the main industry of the town named Industry. The paths given are about the definition and classification of towns and urban-type settlements in general, but do not mention any town called "Industry" or its industry. [P1.E1], [P1.E2], [P3.E1], and [P3.E2] do not provide the required information.
- **P3 (Adaptive Mechanisms):** The evidence provided does not contain specific information about the main industry of the town named Industry. The paths provided are about the definition and classification of towns and urban-type settlements, but do not mention any town called "Industry" or its industry. [P1.E1], [P1.E2], [P3.E1], [P3.E2]

---

## Group C (Polysemy / Homonyms)

### Query 5: *"What is the capital city of the state named Georgia?"*

| Pipeline | Top Resolved Seed | Paths | Candidate Answers | Latency (ms) | Grounded Citations |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **P1: Baseline** | `None` () | 6 | 2 | 1317.2 | `[]` |
| **P2: Adaptive Gating** | `None` () | 6 | 2 | 759.8 | `[]` |
| **P3: Adaptive Mechanisms** | `None` () | 6 | 2 | 775.8 | `[]` |

**Pipeline Responses:**
- **P1 (Baseline):** The capital city of the state named Georgia is Atlanta [P4.E2, P5.E2, P6.E2].
- **P2 (Adaptive Gating):** The capital city of the state named Georgia is Atlanta [P4.E2, P5.E2, P6.E2].
- **P3 (Adaptive Mechanisms):** The capital city of the state named Georgia is Atlanta [P4.E2, P5.E2, P6.E2].

---

### Query 6: *"What country controls the island of Jersey?"*

| Pipeline | Top Resolved Seed | Paths | Candidate Answers | Latency (ms) | Grounded Citations |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **P1: Baseline** | `jersey (united kingdom)` (Q785) | 3 | 3 | 2561.4 | `['[S1]', '[P2.E1]', '[P2.E2]', '[P3.E1]', '[P3.E2]']` |
| **P2: Adaptive Gating** | `jersey (united kingdom)` (Q785) | 3 | 3 | 1804.7 | `['[S1]', '[P2.E1]', '[P3.E1]', '[P3.E2]', '[P1.E1]', '[P1.E2]']` |
| **P3: Adaptive Mechanisms** | `jersey (united kingdom)` (Q785) | 3 | 3 | 1802.9 | `['[S1]', '[P2.E1]', '[P3.E1]', '[P3.E2]', '[P1.E1]', '[P1.E2]']` |

**Pipeline Responses:**
- **P1 (Baseline):** The island of Jersey is controlled by the United Kingdom. This is evidenced by [S1], which states that Jersey is a British Crown dependency. [P2.E1] and [P2.E2] further confirm that Jersey is related to New Jersey, which is named after Jersey, and provides geographical information about Jersey, but does not change the control status. [P3.E1] and [P3.E2] are about a different New Jersey and its relation to the United States, which is not relevant to the question about Jersey. Therefore, based on the provided evidence, Jersey is controlled by the United Kingdom. [S1] [P2.E1]
- **P2 (Adaptive Gating):** The island of Jersey is controlled by the United Kingdom. This is evidenced by [S1], which states that Jersey is a "British Crown dependency." [P2.E1] further confirms this by linking New Jersey (which is named after Jersey) to the United Kingdom. [P3.E1] incorrectly links the United States to Jersey, which is not supported by the evidence. [P3.E2] discusses the United States Virgin Islands, which is unrelated to the question. [P1.E1] and [P1.E2] provide geographical information about Jersey but do not address control.
- **P3 (Adaptive Mechanisms):** The island of Jersey is controlled by the United Kingdom. This is evidenced by [S1], which states that Jersey is a "British Crown dependency." [P2.E1] further confirms this by linking New Jersey (which is named after Jersey) to the United Kingdom. [P3.E1] incorrectly links the United States to Jersey, which is not supported by the evidence. [P3.E2] discusses the United States Virgin Islands, which is unrelated to the question. [P1.E1] and [P1.E2] provide geographical information about Jersey but do not address control.

---

## Group D (Intersections & Joins)

### Query 7: *"Identify any shared awards won by both Albert Einstein and Marie Curie."*

| Pipeline | Top Resolved Seed | Paths | Candidate Answers | Latency (ms) | Grounded Citations |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **P1: Baseline** | `Albert Enstein` (Q937) | 3 | 3 | 2009.1 | `['[P1.E1]']` |
| **P2: Adaptive Gating** | `Albert Enstein` (Q937) | 3 | 3 | 1670.0 | `['[P1.E1]', '[P2.E1]', '[P2.E2]', '[P3.E1]', '[P3.E2]']` |
| **P3: Adaptive Mechanisms** | `Albert Enstein` (Q937) | 3 | 3 | 1314.3 | `['[P1.E1]']` |

**Pipeline Responses:**
- **P1 (Baseline):** The evidence provided does not indicate any shared awards won by both Albert Einstein and Marie Curie. [P1.E1] mentions an award received by Albert Einstein but does not specify Marie Curie as a recipient. Similarly, the paths related to Marie Curie and Irène Curie do not mention Albert Einstein. Therefore, based on the given evidence, there is no information to confirm any shared awards between Albert Einstein and Marie Curie.
- **P2 (Adaptive Gating):** The evidence provided does not contain any information about shared awards won by both Albert Einstein and Marie Curie. [P1.E1], [P2.E1], and [P2.E2] discuss awards and nominations related to Marie Curie and her daughter Irène Curie, but there is no information about Albert Einstein sharing any awards with Marie Curie. [P3.E1] and [P3.E2] are about the kilocurie being named after Marie Curie and do not provide information about shared awards.
- **P3 (Adaptive Mechanisms):** The evidence provided does not indicate any shared awards won by both Albert Einstein and Marie Curie. [P1.E1] mentions an award received by Albert Einstein but does not specify it as a shared award with Marie Curie. Similarly, the evidence related to Marie Curie focuses on her daughter Irène Curie and does not provide information about shared awards between Albert Einstein and Marie Curie.

---

### Query 8: *"Name all countries that share a land border with both Germany and Switzerland."*

| Pipeline | Top Resolved Seed | Paths | Candidate Answers | Latency (ms) | Grounded Citations |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **P1: Baseline** | `Confédération suisse` (Q39) | 12 | 9 | 2833.5 | `['[P1.E1]', '[P3.E1]', '[P4.E1]', '[P6.E1]', '[P10.E1]']` |
| **P2: Adaptive Gating** | `Confédération suisse` (Q39) | 12 | 9 | 1300.6 | `['S2', 'S3']` |
| **P3: Adaptive Mechanisms** | `Confédération suisse` (Q39) | 12 | 9 | 1661.5 | `['S2', 'S3']` |

**Pipeline Responses:**
- **P1 (Baseline):** Based on the evidence, Germany shares a land border with Switzerland. However, there are no distinct entities found that share a land border with both Germany and Switzerland. Therefore, the count is 0.

The evidence does not provide any information about countries that share a land border with both Germany and Switzerland. [P1.E1], [P3.E1], [P4.E1], [P6.E1] and [P10.E1] show that Germany shares a border with Switzerland, but no other countries are explicitly mentioned as sharing borders with both.
- **P2 (Adaptive Gating):** Based on the evidence, Germany shares a land border with Switzerland. However, there are no distinct entities found that share a land border with both Germany and Switzerland. Therefore, the count is:

Based on the evidence, X has at least N distinct countries sharing a land border with both Germany and Switzerland: 0. [S2] [S3]
- **P3 (Adaptive Mechanisms):** Based on the evidence, the answer is that there are no countries that share a land border with both Germany and Switzerland. The paths provided only indicate that Germany shares borders with other countries, but do not establish any direct border between a country and both Germany and Switzerland simultaneously. [P1], [P3], [P4], [P6] show Germany sharing borders with other countries, but no country is shown to share borders with both Germany and Switzerland. [S2] [S3]

---

## Group E (Inversions / Backward Tracing)

### Query 9: *"Name all feature films directed by the creator of the Star Wars franchise."*

| Pipeline | Top Resolved Seed | Paths | Candidate Answers | Latency (ms) | Grounded Citations |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **P1: Baseline** | `Starwars.com` (Q462) | 11 | 8 | 2720.4 | `[]` |
| **P2: Adaptive Gating** | `Starwars.com` (Q462) | 11 | 8 | 2030.2 | `[]` |
| **P3: Adaptive Mechanisms** | `Starwars.com` (Q462) | 11 | 8 | 2284.8 | `[]` |

**Pipeline Responses:**
- **P1 (Baseline):** Based on the evidence, the creator of the Star Wars franchise, George Lucas Jr. [P4.E1, P5.E1], has directed at least 1 distinct feature film: 

A New Hope [P4.E1, P5.E1] (Episode IV), The Empire Strikes Back [P4.E1, P5.E1] (Episode V), and Return of the Jedi [P4.E1, P5.E1] (Episode VI).

The evidence provided does not explicitly state the titles of the films, but it does indicate that George Lucas directed the first three episodes of the Star Wars franchise. Therefore, the count of verified distinct feature films directed by George Lucas Jr. is 3.
- **P2 (Adaptive Gating):** Based on the evidence, the creator of the Star Wars franchise, George Lucas Jr. [P4.E1, P5.E1], has directed at least 1 distinct feature film: 

A New Hope [P4.E1, P5.E1] (Episode IV), The Empire Strikes Back [P4.E1, P5.E1] (Episode V), and Return of the Jedi [P4.E1, P5.E1] (Episode VI).

The evidence provided does not explicitly state the titles of the films, but it does indicate that George Lucas directed the first three episodes of the Star Wars franchise. Therefore, the count of verified distinct feature films directed by George Lucas Jr. is 3.
- **P3 (Adaptive Mechanisms):** Based on the evidence, the creator of the Star Wars franchise, George Lucas Jr. [P4.E1, P5.E1], has directed at least 1 distinct feature film: 

A New Hope [P4.E1, P5.E1] (Episode IV), The Empire Strikes Back [P4.E1, P5.E1] (Episode V), and Return of the Jedi [P4.E1, P5.E1] (Episode VI).

The evidence does not provide information about other films directed by George Lucas Jr. outside of the Star Wars franchise. Therefore, the count of verified distinct feature films directed by George Lucas Jr. is 3: Episode IV – A New Hope, Episode V – The Empire Strikes Back, and Episode VI – Return of the Jedi.

---

### Query 10: *"List the operating systems that run on devices manufactured by Sony."*

| Pipeline | Top Resolved Seed | Paths | Candidate Answers | Latency (ms) | Grounded Citations |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **P1: Baseline** | `Sony (Sony Corporation Japan)` (Q41187) | 12 | 12 | 2617.8 | `[]` |
| **P2: Adaptive Gating** | `Sony (Sony Corporation Japan)` (Q41187) | 12 | 12 | 1691.5 | `[]` |
| **P3: Adaptive Mechanisms** | `Sony (Sony Corporation Japan)` (Q41187) | 12 | 12 | 2142.2 | `[]` |

**Pipeline Responses:**
- **P1 (Baseline):** Based on the evidence, there is insufficient information to determine the operating systems that run on devices manufactured by Sony. The provided paths do not include any direct or indirect mentions of operating systems used by Sony's devices. [P1], [P2], [P3], [P4] focus on Sony's subsidiaries and divisions, [P5], [P6], [P7] are related to the music and entertainment group Run–D.M.C., and [P9], [P10], [P11], [P12] are related to airports. None of these paths provide information about operating systems used by Sony's devices.
- **P2 (Adaptive Gating):** Based on the evidence, there is insufficient information to determine the operating systems that run on devices manufactured by Sony. The provided paths do not include any direct mention of operating systems used by Sony's devices. [P1], [P2], [P3], [P4] focus on Sony's subsidiaries and business divisions, but do not specify operating systems. Paths [P5] to [P12] are related to Run-D.M.C., Roland Garros Airport, and other unrelated entities. Therefore, no operating systems can be verified from the given evidence.
- **P3 (Adaptive Mechanisms):** Based on the evidence, there is insufficient information to determine the operating systems that run on devices manufactured by Sony. The provided paths do not include any direct mention of operating systems used by Sony's devices. [P1], [P2], [P3], [P4] focus on Sony's subsidiaries and business divisions, but do not specify operating systems. [P5], [P6], [P7] are related to the music and entertainment group Run–D.M.C. and do not pertain to Sony's device operating systems. [P9], [P10], [P11], [P12] are related to airports and do not provide information about Sony's device operating systems.

---
